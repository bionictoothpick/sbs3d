"""
sbs3d - real-time 2D -> 3D side-by-side converter (GPU accelerated)

Pipeline (all heavy work on the GPU):
  capture (screen / webcam / video)  ->  Depth Anything V2 (FP16, CUDA)
  ->  temporal-stable disparity  ->  GPU stereo warp (grid_sample)
  ->  Full-SBS or Half-SBS  ->  window / fullscreen / virtual camera

Run panel.py for the control panel, or this file with options for command-line use.

Hotkeys (in the output window):
  + / -   depth strength          [ / ]   convergence (screen plane)
  h       full / half SBS         s       swap eyes (cross-eye viewing)
  d       show depth map          f       toggle fullscreen
  p       pause                   q / Esc quit
"""

import argparse
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",   # Apache-2.0, fastest
    "base": "depth-anything/Depth-Anything-V2-Base-hf",     # non-commercial licence
    "large": "depth-anything/Depth-Anything-V2-Large-hf",   # non-commercial licence
}


# --------------------------------------------------------------------------- capture
class LatestFrameSource:
    """Runs capture on its own thread and always hands back the newest frame,
    so a slow consumer never builds up lag."""

    def __init__(self):
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.new = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _publish(self, frame):
        with self.lock:
            self.frame = frame
        self.new.set()

    def read(self, timeout=1.0):
        self.new.wait(timeout)
        self.new.clear()
        with self.lock:
            return self.frame

    def stop(self):
        self.running = False


class ScreenSource(LatestFrameSource):
    def __init__(self, monitor=0, fps=60, region=None):
        super().__init__()
        self.monitor, self.fps, self.region = monitor, fps, region

    def _loop(self):
        try:
            import dxcam  # fastest on Windows (DXGI desktop duplication)
            cam = dxcam.create(output_idx=self.monitor, output_color="BGR")
            cam.start(target_fps=self.fps, video_mode=True, region=self.region)
            try:
                while self.running:
                    f = cam.get_latest_frame()
                    if f is not None:
                        self._publish(f)
            finally:
                cam.stop()
                try:
                    cam.release()
                except Exception:  # noqa: BLE001
                    pass
                del cam
            return
        except Exception as e:  # noqa: BLE001
            print(f"[screen] dxcam unavailable ({e}); falling back to mss")
        import mss
        with mss.mss() as sct:
            mon = sct.monitors[self.monitor + 1]
            if self.region:
                l, t, r, b = self.region
                mon = {"left": mon["left"] + l, "top": mon["top"] + t,
                       "width": r - l, "height": b - t}
            period = 1.0 / self.fps
            while self.running:
                t0 = time.perf_counter()
                f = np.asarray(sct.grab(mon))[:, :, :3]
                self._publish(np.ascontiguousarray(f))
                dt = period - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)


def _win32():
    """ctypes helpers for finding windows (Windows only, no extra installs)."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    try:  # real pixel coordinates on scaled (125%/150%) displays
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        user32.SetProcessDPIAware()
    return ctypes, wintypes, user32


def list_windows():
    """Return [(hwnd, title)] of visible top-level windows with a title."""
    ctypes, wintypes, user32 = _win32()
    out = []
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                out.append((hwnd, buf.value))
        return True

    user32.EnumWindows(proto(cb), 0)
    return out


def find_window(query):
    q = query.lower()
    matches = [(h, t) for h, t in list_windows() if q in t.lower() and t != "sbs3d"]
    if not matches:
        raise RuntimeError(f"No window title contains '{query}'. Try --list-windows")
    exact = [m for m in matches if m[1].lower() == q]
    hwnd, title = (exact or matches)[0]
    print(f"[window] capturing: {title}")
    return hwnd


class WindowSource(LatestFrameSource):
    """Captures one window's client area (no title bar/borders) and follows it if it
    moves or resizes. The window must be visible on screen (not covered or minimized)."""

    def __init__(self, query, fps=60):
        super().__init__()
        self.hwnd = find_window(query)
        self.fps = fps

    def _client_rect(self):
        ctypes, wintypes, user32 = _win32()
        if user32.IsIconic(self.hwnd) or not user32.IsWindow(self.hwnd):
            return None
        r = wintypes.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(r))
        pt = wintypes.POINT(0, 0)
        user32.ClientToScreen(self.hwnd, ctypes.byref(pt))
        w, h = r.right - r.left, r.bottom - r.top
        if w < 16 or h < 16:
            return None
        return {"left": pt.x, "top": pt.y, "width": w - w % 2, "height": h - h % 2}

    def _loop(self):
        import mss
        period = 1.0 / self.fps
        with mss.mss() as sct:
            while self.running:
                t0 = time.perf_counter()
                rect = self._client_rect()
                if rect is None:
                    time.sleep(0.1)  # minimized or closed - wait
                    continue
                f = np.asarray(sct.grab(rect))[:, :, :3]
                self._publish(np.ascontiguousarray(f))
                dt = period - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)


class CVSource(LatestFrameSource):
    """Webcam index or video file path."""

    def __init__(self, src, width=None, height=None, loop=True):
        super().__init__()
        self.is_file = not str(src).isdigit()
        self.cap = cv2.VideoCapture(src if self.is_file else int(src),
                                    cv2.CAP_ANY if self.is_file else cv2.CAP_DSHOW
                                    if sys.platform == "win32" else cv2.CAP_ANY)
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, 60)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open source: {src}")
        self.loop = loop
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.file_period = 1.0 / fps if (self.is_file and fps and fps > 0) else 0

    def _loop(self):
        while self.running:
            t0 = time.perf_counter()
            ok, f = self.cap.read()
            if not ok:
                if self.is_file and self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.01)
                continue
            self._publish(f)
            if self.file_period:  # play files at their native speed
                dt = self.file_period - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)
        self.cap.release()


# --------------------------------------------------------------------------- depth
class DepthEstimator:
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, model="small", size=518, device="cuda", compile_model=False):
        from transformers import AutoModelForDepthEstimation

        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.size = size - size % 14  # ViT patch size
        name = MODELS.get(model, model)
        print(f"[depth] loading {name} ...")
        self.model = AutoModelForDepthEstimation.from_pretrained(name, torch_dtype=self.dtype)
        self.model = self.model.to(device).eval()
        if compile_model:
            try:
                self.model = torch.compile(self.model, mode="max-autotune")
                print("[depth] torch.compile enabled")
            except Exception as e:  # noqa: BLE001
                print(f"[depth] torch.compile failed ({e}); continuing without it")
        self.mean = torch.tensor(self.MEAN, device=device, dtype=self.dtype).view(1, 3, 1, 1)
        self.std = torch.tensor(self.STD, device=device, dtype=self.dtype).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, rgb):
        """rgb: 1x3xHxW in [0,1] on GPU. Returns 1x1xhxw relative disparity (bigger = nearer)."""
        _, _, H, W = rgb.shape
        s = self.size / max(H, W)  # keep aspect, long side = size
        h = max(14, int(round(H * s / 14)) * 14)
        w = max(14, int(round(W * s / 14)) * 14)
        x = F.interpolate(rgb, size=(h, w), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        out = self.model(pixel_values=x.contiguous(memory_format=torch.channels_last)
                         if x.is_cuda else x).predicted_depth
        return out.unsqueeze(1).float()


# --------------------------------------------------------------------------- stereo
class StereoRenderer:
    def __init__(self, device):
        self.device = device
        self.lo = None
        self.hi = None
        self.prev = None
        self.grid_cache = {}

    def _base_grid(self, H, W):
        key = (H, W)
        if key not in self.grid_cache:
            ys = torch.linspace(-1, 1, H, device=self.device)
            xs = torch.linspace(-1, 1, W, device=self.device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.grid_cache[key] = (gx.unsqueeze(0), gy.unsqueeze(0))
        return self.grid_cache[key]

    @torch.inference_mode()
    def normalize(self, disp, ema=0.9, temporal=0.0):
        """Map raw model output to 0..1 with range smoothed over time (stops 'breathing')."""
        flat = disp.flatten()
        if flat.numel() > 65536:
            flat = flat[:: flat.numel() // 65536 + 1]
        lo, hi = torch.quantile(flat, torch.tensor([0.02, 0.98], device=disp.device))
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo = ema * self.lo + (1 - ema) * lo
            self.hi = ema * self.hi + (1 - ema) * hi
        d = ((disp - self.lo) / (self.hi - self.lo).clamp_min(1e-6)).clamp(0, 1)
        if temporal > 0 and self.prev is not None and self.prev.shape == d.shape:
            d = temporal * self.prev + (1 - temporal) * d
        self.prev = d
        return d

    @torch.inference_mode()
    def render(self, img, d, strength, convergence, half, swap, edge_dilate=5):
        """img: 1x3xHxW (any float), d: 1x1xhxw in 0..1 (1 = near).
        strength = max total parallax as fraction of image width."""
        _, _, H, W = img.shape
        # Grow foreground slightly so object edges pull from the object, not the background.
        if edge_dilate > 1:
            d = F.max_pool2d(d, edge_dilate, stride=1, padding=edge_dilate // 2)
        d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
        d = F.avg_pool2d(d, 3, stride=1, padding=1)  # soften steps

        # parallax in normalized coords (full width = 2.0). Near (d>conv) pops out.
        shift = (d[:, 0] - convergence) * strength  # fraction of width, per eye total
        gx, gy = self._base_grid(H, W)
        # left eye: near content shifts right  -> sample from x - s/2
        gl = torch.stack((gx - shift, gy), dim=-1)
        gr = torch.stack((gx + shift, gy), dim=-1)
        both = torch.cat((img, img), 0)
        grid = torch.cat((gl, gr), 0).to(img.dtype)
        lr = F.grid_sample(both, grid, mode="bilinear", padding_mode="border",
                           align_corners=True)
        left, right = lr[0:1], lr[1:2]
        if swap:
            left, right = right, left
        if half:
            left = F.interpolate(left, size=(H, W // 2), mode="bilinear", align_corners=False)
            right = F.interpolate(right, size=(H, W - W // 2), mode="bilinear", align_corners=False)
        return torch.cat((left, right), dim=3)




# --------------------------------------------------------------------------- engine
from dataclasses import asdict, dataclass, fields  # noqa: E402


@dataclass
class Settings:
    """Everything here can be changed while running, except source/model/compile
    (those take effect on the next Start)."""
    source: str = "monitor:0"      # monitor:N | window:<title> | camera:N | file:<path>
    model: str = "small"
    compile: bool = False
    depth_size: int = 518
    strength: float = 0.035
    convergence: float = 0.35
    temporal: float = 0.3
    fps_limit: int = 0             # 0 = unlimited
    half: bool = False
    swap: bool = False
    show_depth: bool = False
    paused: bool = False
    preview: bool = True
    fullscreen: bool = False
    hud: bool = True
    vcam: bool = False
    out_width: int = 0

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self):
        return asdict(self)


def list_monitors():
    """[(index, 'WxH')] for each monitor."""
    try:
        import mss
        with mss.mss() as sct:
            return [(i, f"{m['width']}x{m['height']}") for i, m in enumerate(sct.monitors[1:])]
    except Exception:  # noqa: BLE001
        return [(0, "")]


def precise_wait_until(t_target):
    """Sleep until perf_counter() == t_target with ~0.1 ms accuracy."""
    while True:
        rem = t_target - time.perf_counter()
        if rem <= 0:
            return
        if rem > 0.002:
            time.sleep(rem - 0.0015)
        # last ~1.5 ms: spin (short, keeps frame pacing smooth)


def _hi_res_timer():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:  # noqa: BLE001
            pass


_DEPTH_CACHE = {}


class Engine:
    """Runs the capture -> depth -> stereo -> output loop on a worker thread.
    The control panel only changes `settings`; the engine reads them every frame."""

    WIN = "sbs3d"

    def __init__(self, settings: Settings):
        self.s = settings
        self.thread = None
        self.running = False
        self.status = "Stopped"
        self.fps = 0.0
        self.gpu_ms = 0.0
        self.error = None
        self.out_size = None
        _hi_res_timer()

    # -- control --------------------------------------------------------------
    @property
    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        if self.active:
            return
        self.running, self.error = True, None
        self.thread = threading.Thread(target=self._run_safe, daemon=True)
        self.thread.start()

    def stop(self, wait=True):
        self.running = False
        if wait and self.thread is not None:
            self.thread.join(timeout=5)

    def run_blocking(self):
        self.running = True
        self._run_safe()

    # -- internals ------------------------------------------------------------
    def _open_source(self, cap_fps):
        kind, _, arg = self.s.source.partition(":")
        if kind == "monitor":
            return ScreenSource(int(arg or 0), cap_fps).start()
        if kind == "window":
            return WindowSource(arg, cap_fps).start()
        if kind == "camera":
            return CVSource(arg or "0").start()
        if kind == "file":
            return CVSource(arg).start()
        raise ValueError(f"Unknown source '{self.s.source}'")

    def _get_depth(self, device):
        key = (self.s.model, device, self.s.compile)
        if key not in _DEPTH_CACHE:
            self.status = f"Loading model '{self.s.model}' (first time downloads it)..."
            _DEPTH_CACHE.clear()  # free VRAM from a previous model
            if device == "cuda":
                torch.cuda.empty_cache()
            _DEPTH_CACHE[key] = DepthEstimator(self.s.model, self.s.depth_size, device,
                                               self.s.compile)
        return _DEPTH_CACHE[key]

    def _run_safe(self):
        try:
            self._run()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.error = str(e)
            self.status = f"Error: {e}"
        finally:
            self.running = False
            if self.error is None:
                self.status = "Stopped"

    def _run(self):
        s = self.s
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
        dtype = torch.float16 if device == "cuda" else torch.float32

        depth = self._get_depth(device)
        stereo = StereoRenderer(device)
        cap_fps = s.fps_limit if s.fps_limit > 0 else 144
        self.status = f"Opening {s.source} ..."
        src = self._open_source(cap_fps)

        vcam = None
        win_open = False
        win_full = None
        pinned = None
        last_out = None
        frames, t_fps = 0, time.perf_counter()
        next_t = time.perf_counter()
        gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU (slow)"
        self.status = f"Running on {gpu_name}"
        try:
            while self.running:
                # ---------------- frame limiter
                if s.fps_limit > 0:
                    period = 1.0 / s.fps_limit
                    next_t += period
                    now = time.perf_counter()
                    if next_t < now - period:  # fell behind: don't try to catch up
                        next_t = now
                    precise_wait_until(next_t)
                else:
                    next_t = time.perf_counter()

                # ---------------- process
                if not s.paused or last_out is None:
                    frame = src.read(0.5)
                    if frame is None:
                        continue
                    t0 = time.perf_counter()
                    if frame.ndim == 3 and frame.shape[2] == 4:
                        frame = frame[:, :, :3]
                    if device == "cuda":
                        if pinned is None or pinned.shape != frame.shape:
                            pinned = torch.empty(frame.shape, dtype=torch.uint8).pin_memory()
                        pinned.numpy()[...] = frame
                        t = pinned.to(device, non_blocking=True)
                    else:
                        t = torch.from_numpy(np.ascontiguousarray(frame))
                    bgr = t.permute(2, 0, 1).unsqueeze(0).to(dtype) / 255.0

                    depth.size = max(14, s.depth_size - s.depth_size % 14)
                    raw = depth(bgr[:, [2, 1, 0]])
                    d = stereo.normalize(raw, temporal=s.temporal)
                    if s.show_depth:
                        out = F.interpolate(d, size=bgr.shape[2:], mode="bilinear")
                        out = out.to(dtype).expand(-1, 3, -1, -1)
                        if not s.half:
                            out = torch.cat((out, out), dim=3)
                    else:
                        out = stereo.render(bgr, d.to(dtype), s.strength, s.convergence,
                                            s.half, s.swap)
                    if s.out_width and out.shape[3] != s.out_width:
                        oh = round(out.shape[2] * s.out_width / out.shape[3])
                        out = F.interpolate(out, size=(oh, s.out_width), mode="bilinear")
                    last_out = (out[0].clamp(0, 1) * 255).to(torch.uint8) \
                        .permute(1, 2, 0).contiguous().cpu().numpy()
                    ms = (time.perf_counter() - t0) * 1000
                    self.gpu_ms = ms if self.gpu_ms == 0 else 0.9 * self.gpu_ms + 0.1 * ms
                    self.out_size = (last_out.shape[1], last_out.shape[0])

                elif s.fps_limit == 0:
                    time.sleep(0.01)  # paused: don't spin the CPU

                frames += 1
                now = time.perf_counter()
                if now - t_fps >= 0.5:
                    self.fps = frames / (now - t_fps)
                    frames, t_fps = 0, now

                # ---------------- virtual camera
                if s.vcam:
                    h, w = last_out.shape[:2]
                    if vcam is not None and (vcam.width != w or vcam.height != h):
                        vcam.close()
                        vcam = None
                    if vcam is None:
                        import pyvirtualcam
                        vcam = pyvirtualcam.Camera(width=w, height=h, fps=s.fps_limit or 60,
                                                   fmt=pyvirtualcam.PixelFormat.BGR)
                        print(f"[vcam] {w}x{h} -> {vcam.device}")
                    vcam.send(last_out)
                elif vcam is not None:
                    vcam.close()
                    vcam = None

                # ---------------- preview window
                if s.preview:
                    if not win_open:
                        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
                        h, w = last_out.shape[:2]
                        sc = min(1.0, 1600 / w)
                        cv2.resizeWindow(self.WIN, int(w * sc), int(h * sc))
                        win_open, win_full = True, None
                    if win_full != s.fullscreen:
                        cv2.setWindowProperty(self.WIN, cv2.WND_PROP_FULLSCREEN,
                                              cv2.WINDOW_FULLSCREEN if s.fullscreen
                                              else cv2.WINDOW_NORMAL)
                        win_full = s.fullscreen
                    view = last_out
                    if s.hud and not s.fullscreen:
                        view = last_out.copy()
                        lim = f"/{s.fps_limit}" if s.fps_limit else ""
                        hud = (f"{self.fps:5.1f}{lim} fps  {self.gpu_ms:4.1f} ms  "
                               f"str {s.strength:.3f}  conv {s.convergence:.2f}  "
                               f"{'HSBS' if s.half else 'FSBS'}{'  SWAP' if s.swap else ''}"
                               f"{'  PAUSED' if s.paused else ''}")
                        cv2.putText(view, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                        cv2.putText(view, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
                    cv2.imshow(self.WIN, view)
                    k = cv2.waitKey(1) & 0xFF
                    self._hotkey(k)
                    # user closed the window with the X button
                    if cv2.getWindowProperty(self.WIN, cv2.WND_PROP_VISIBLE) < 1:
                        s.preview = False
                elif win_open:
                    cv2.destroyWindow(self.WIN)
                    cv2.waitKey(1)
                    win_open = False
                elif not s.vcam and s.fps_limit == 0:
                    time.sleep(0.005)  # nothing to output; don't spin
        finally:
            src.stop()
            if vcam is not None:
                vcam.close()
            if win_open:
                cv2.destroyWindow(self.WIN)
                cv2.waitKey(1)

    def _hotkey(self, k):
        s = self.s
        if k == 255:
            return
        if k in (ord("q"), 27):
            self.running = False
        elif k in (ord("+"), ord("=")):
            s.strength = round(min(0.15, s.strength + 0.005), 3)
        elif k in (ord("-"), ord("_")):
            s.strength = round(max(0.0, s.strength - 0.005), 3)
        elif k == ord("]"):
            s.convergence = round(min(1.0, s.convergence + 0.05), 2)
        elif k == ord("["):
            s.convergence = round(max(0.0, s.convergence - 0.05), 2)
        elif k == ord("h"):
            s.half = not s.half
        elif k == ord("s"):
            s.swap = not s.swap
        elif k == ord("d"):
            s.show_depth = not s.show_depth
        elif k == ord("p"):
            s.paused = not s.paused
        elif k == ord("f"):
            s.fullscreen = not s.fullscreen


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Real-time 2D to 3D SBS converter (command line)")
    ap.add_argument("--source", default="screen",
                    help="'screen', a webcam index (0,1,..) or a video file path")
    ap.add_argument("--window", default=None, help="capture one window: part of its title")
    ap.add_argument("--list-windows", action="store_true", help="print open window titles and exit")
    ap.add_argument("--monitor", type=int, default=0)
    ap.add_argument("--model", default="small", help="small | base | large | HF model id")
    ap.add_argument("--depth-size", type=int, default=518)
    ap.add_argument("--strength", type=float, default=0.035)
    ap.add_argument("--convergence", type=float, default=0.35)
    ap.add_argument("--temporal", type=float, default=0.3)
    ap.add_argument("--fps-limit", type=int, default=0, help="cap output fps (0 = unlimited)")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--out-width", type=int, default=0)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--vcam", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()

    if a.list_windows:
        for _, title in list_windows():
            print(" ", title)
        return

    if a.window:
        src = f"window:{a.window}"
    elif a.source == "screen":
        src = f"monitor:{a.monitor}"
    elif str(a.source).isdigit():
        src = f"camera:{a.source}"
    else:
        src = f"file:{a.source}"

    s = Settings(source=src, model=a.model, compile=a.compile, depth_size=a.depth_size,
                 strength=a.strength, convergence=a.convergence, temporal=a.temporal,
                 fps_limit=a.fps_limit, half=a.half, swap=a.swap, preview=not a.no_window,
                 fullscreen=a.fullscreen, vcam=a.vcam, out_width=a.out_width)
    print("[run] hotkeys: +/- strength  [/] convergence  h half  s swap  d depth  f full  p pause  q quit")
    eng = Engine(s)
    try:
        eng.run_blocking()
    except KeyboardInterrupt:
        eng.running = False
    if eng.error:
        sys.exit(1)


if __name__ == "__main__":
    main()
