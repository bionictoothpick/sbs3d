"""
sbs3d control panel - pick a source, tune the 3D live, cap the frame rate.
Run:  python panel.py      (or double-click run.bat)
"""

import json
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "settings.json")

BG, PANEL, FG, DIM, ACCENT = "#1e1f24", "#2a2c33", "#e8e8ea", "#9a9ca5", "#4cc38a"
FPS_PRESETS = ["Unlimited", "24", "30", "48", "60", "72", "90", "120", "144"]
SOURCE_TYPES = ["Monitor", "Window", "Webcam", "Video file"]


class Panel:
    def __init__(self, root, engine_mod):
        self.root = root
        self.m = engine_mod
        self.s = self._load_settings()
        self.engine = engine_mod.Engine(self.s)
        self._sync_guard = False
        self._restarting = False
        self.source_map = {}  # display text -> source spec

        root.title("sbs3d - 2D to 3D")
        root.configure(bg=BG)
        root.resizable(False, False)
        self._style()
        self._build()
        self._refresh_sources(select_current=True)
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(250, self._poll)

    # ------------------------------------------------------------------ setup
    def _load_settings(self):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                s = self.m.Settings.from_dict(json.load(f))
        except Exception:  # noqa: BLE001
            s = self.m.Settings()
        s.paused = False
        s.show_depth = False
        return s

    def _save_settings(self):
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.s.to_dict(), f, indent=2)
        except Exception as e:  # noqa: BLE001
            print(f"[panel] could not save settings: {e}")

    def _style(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL,
                     bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL,
                     font=("Segoe UI", 10))
        st.configure("TLabelframe", background=BG, bordercolor="#3a3d46")
        st.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                     font=("Segoe UI Semibold", 10))
        st.configure("Dim.TLabel", foreground=DIM)
        st.configure("Val.TLabel", foreground=FG, font=("Consolas", 10))
        st.configure("Status.TLabel", background=PANEL, foreground=FG, padding=6,
                     font=("Consolas", 10))
        st.configure("TCheckbutton", background=BG, foreground=FG)
        st.map("TCheckbutton", background=[("active", BG)])
        st.configure("TButton", background=PANEL, foreground=FG, padding=(10, 4))
        st.map("TButton", background=[("active", "#3a3d46")])
        st.configure("Go.TButton", background=ACCENT, foreground="#0f1a14",
                     font=("Segoe UI Semibold", 11), padding=(16, 6))
        st.map("Go.TButton", background=[("active", "#5fd69c")])
        st.configure("Stop.TButton", background="#d9534f", foreground="white",
                     font=("Segoe UI Semibold", 11), padding=(16, 6))
        st.map("Stop.TButton", background=[("active", "#e46c68")])
        st.configure("TCombobox", arrowcolor=FG, foreground=FG)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL)],
               foreground=[("readonly", FG)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        st.configure("Horizontal.TScale", background=BG, troughcolor=PANEL)

    def _build(self):
        pad = dict(padx=10, pady=(8, 0), sticky="ew")
        main = ttk.Frame(self.root, padding=(4, 4, 4, 10))
        main.grid(row=0, column=0)

        # ---------------- source
        f = ttk.LabelFrame(main, text="Source", padding=8)
        f.grid(row=0, column=0, **pad)
        self.v_type = tk.StringVar(value=self._type_of(self.s.source))
        cb = ttk.Combobox(f, textvariable=self.v_type, values=SOURCE_TYPES,
                          state="readonly", width=11)
        cb.grid(row=0, column=0, padx=(0, 6))
        cb.bind("<<ComboboxSelected>>", lambda e: self._refresh_sources())
        self.v_src = tk.StringVar()
        self.cb_src = ttk.Combobox(f, textvariable=self.v_src, state="readonly", width=38)
        self.cb_src.grid(row=0, column=1)
        self.cb_src.bind("<<ComboboxSelected>>", lambda e: self._on_source_picked())
        self.btn_refresh = ttk.Button(f, text="⟳", width=3,
                                      command=lambda: self._refresh_sources(True))
        self.btn_refresh.grid(row=0, column=2, padx=(6, 0))
        self.btn_browse = ttk.Button(f, text="Browse…", command=self._browse)
        self.btn_browse.grid(row=0, column=2, padx=(6, 0))
        self.lbl_src_note = ttk.Label(f, text="", style="Dim.TLabel")
        self.lbl_src_note.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # ---------------- 3D
        f = ttk.LabelFrame(main, text="3D", padding=8)
        f.grid(row=1, column=0, **pad)
        f.columnconfigure(1, weight=1)
        self.v_strength = self._slider(f, 0, "Depth strength", "strength", 0.0, 0.10, "{:.3f}")
        self.v_conv = self._slider(f, 1, "Convergence", "convergence", 0.0, 1.0, "{:.2f}",
                                   hint="0 = everything pops out, 1 = everything behind screen")
        self.v_temp = self._slider(f, 3, "Smoothing", "temporal", 0.0, 0.9, "{:.2f}",
                                   hint="less flicker ↔ less ghosting on fast motion")

        # ---------------- depth model
        f = ttk.LabelFrame(main, text="Depth model", padding=8)
        f.grid(row=2, column=0, **pad)
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text="Model").grid(row=0, column=0, sticky="w")
        self.v_model = tk.StringVar(value=self.s.model)
        cbm = ttk.Combobox(f, textvariable=self.v_model, state="readonly", width=24,
                           values=["small", "base", "large"])
        cbm.grid(row=0, column=1, sticky="w", padx=8)
        cbm.bind("<<ComboboxSelected>>", lambda e: self._set_restart("model", self.v_model.get()))
        ttk.Label(f, text="small = fastest", style="Dim.TLabel").grid(row=0, column=2, sticky="e")
        self.v_dsize = self._slider(f, 1, "Detail", "depth_size", 196, 812, "{:.0f}px",
                                    integer=True, step=14,
                                    hint="lower = faster, higher = sharper depth edges")

        # ---------------- output
        f = ttk.LabelFrame(main, text="Output", padding=8)
        f.grid(row=3, column=0, **pad)
        self.v_half = self._check(f, "Half SBS (3D TVs)", "half", 0, 0)
        self.v_swap = self._check(f, "Swap eyes (cross-eye)", "swap", 0, 1)
        self.v_depth = self._check(f, "Show depth map", "show_depth", 0, 2)
        self.v_prev = self._check(f, "Preview window", "preview", 1, 0)
        self.v_full = self._check(f, "Fullscreen", "fullscreen", 1, 1)
        self.v_hud = self._check(f, "HUD on preview", "hud", 1, 2)
        self.v_vcam = self._check(f, "Virtual camera (OBS / VR apps)", "vcam", 2, 0, span=2)

        # ---------------- frame limiter
        f = ttk.LabelFrame(main, text="Frame limiter", padding=8)
        f.grid(row=4, column=0, **pad)
        ttk.Label(f, text="Max FPS").grid(row=0, column=0, sticky="w")
        self.v_fps = tk.StringVar(value=str(self.s.fps_limit) if self.s.fps_limit else "Unlimited")
        cbf = ttk.Combobox(f, textvariable=self.v_fps, values=FPS_PRESETS, width=10)
        cbf.grid(row=0, column=1, padx=8)
        cbf.bind("<<ComboboxSelected>>", lambda e: self._apply_fps())
        cbf.bind("<Return>", lambda e: self._apply_fps())
        cbf.bind("<FocusOut>", lambda e: self._apply_fps())
        ttk.Label(f, text="pick or type a number · lower = less GPU load, steadier pacing",
                  style="Dim.TLabel").grid(row=0, column=2, sticky="w")

        # ---------------- buttons + status
        b = ttk.Frame(main)
        b.grid(row=5, column=0, padx=10, pady=(12, 0), sticky="ew")
        b.columnconfigure(2, weight=1)
        self.btn_go = ttk.Button(b, text="▶  Start", style="Go.TButton", command=self._toggle)
        self.btn_go.grid(row=0, column=0)
        self.btn_pause = ttk.Button(b, text="Pause", command=self._pause)
        self.btn_pause.grid(row=0, column=1, padx=8)
        ttk.Button(b, text="Save settings", command=self._save_clicked).grid(row=0, column=3, padx=(8, 0))
        ttk.Label(b, text="Keys in preview: +/- [ ] h s d f p q", style="Dim.TLabel") \
            .grid(row=0, column=2, sticky="e")
        self._flash_until = 0

        self.v_status = tk.StringVar(value="Stopped")
        ttk.Label(main, textvariable=self.v_status, style="Status.TLabel", width=62) \
            .grid(row=6, column=0, padx=10, pady=(10, 0), sticky="ew")

    # ------------------------------------------------------------------ widgets
    def _slider(self, parent, row, label, attr, lo, hi, fmt, integer=False, step=None, hint=None):
        ttk.Label(parent, text=label, width=14).grid(row=row, column=0, sticky="w")
        var = tk.DoubleVar(value=getattr(self.s, attr))
        val = ttk.Label(parent, text=fmt.format(var.get()), style="Val.TLabel", width=8)
        sc = ttk.Scale(parent, from_=lo, to=hi, variable=var, length=300)
        sc.grid(row=row, column=1, sticky="ew", padx=8)
        val.grid(row=row, column=2, sticky="e")

        def changed(*_):
            v = var.get()
            if step:
                v = lo + round((v - lo) / step) * step
            if integer:
                v = int(round(v))
            val.configure(text=fmt.format(v))
            if not self._sync_guard:
                setattr(self.s, attr, v)

        var.trace_add("write", changed)
        if hint:
            ttk.Label(parent, text=hint, style="Dim.TLabel").grid(
                row=row + 1, column=1, columnspan=2, sticky="w", padx=8)
        var._attr = attr  # for syncing back from hotkeys
        return var

    def _check(self, parent, text, attr, row, col, span=1):
        var = tk.BooleanVar(value=getattr(self.s, attr))

        def changed(*_):
            if not self._sync_guard:
                setattr(self.s, attr, bool(var.get()))

        var.trace_add("write", changed)
        ttk.Checkbutton(parent, text=text, variable=var).grid(
            row=row, column=col, columnspan=span, sticky="w", padx=(0, 18), pady=2)
        var._attr = attr
        return var

    # ------------------------------------------------------------------ sources
    @staticmethod
    def _type_of(spec):
        return {"monitor": "Monitor", "window": "Window", "camera": "Webcam",
                "file": "Video file"}.get(spec.partition(":")[0], "Monitor")

    def _refresh_sources(self, select_current=False):
        t = self.v_type.get()
        items = {}
        note = ""
        if t == "Monitor":
            for i, size in self.m.list_monitors():
                items[f"Monitor {i + 1}  {size}"] = f"monitor:{i}"
            note = "Tip: show the 3D on a different monitor than the one you capture."
        elif t == "Window":
            if sys.platform == "win32":
                for _, title in self.m.list_windows():
                    if title in ("sbs3d", "sbs3d - 2D to 3D", "Program Manager"):
                        continue
                    items[title[:80]] = f"window:{title}"
            note = "The window must stay visible (not covered or minimized)."
        elif t == "Webcam":
            for i in range(4):
                items[f"Webcam {i}"] = f"camera:{i}"
        elif t == "Video file":
            kind, _, arg = self.s.source.partition(":")
            if kind == "file" and arg:
                items[os.path.basename(arg)] = self.s.source
            note = "Plays at the video's own speed and loops."

        self.source_map = items
        self.cb_src.configure(values=list(items))
        self.lbl_src_note.configure(text=note)
        if t == "Video file":
            self.btn_refresh.grid_remove()
            self.btn_browse.grid()
        else:
            self.btn_browse.grid_remove()
            self.btn_refresh.grid()

        current = [k for k, v in items.items() if v == self.s.source]
        if current:
            self.v_src.set(current[0])
        elif items and not select_current:
            first = next(iter(items))
            self.v_src.set(first)
            self._on_source_picked()
        elif not items:
            self.v_src.set("")

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Choose a video",
            filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.wmv"), ("All", "*.*")])
        if path:
            self.source_map = {os.path.basename(path): f"file:{path}"}
            self.cb_src.configure(values=list(self.source_map))
            self.v_src.set(os.path.basename(path))
            self._on_source_picked()

    def _on_source_picked(self):
        spec = self.source_map.get(self.v_src.get())
        if spec:
            self._set_restart("source", spec)

    def _set_restart(self, attr, value):
        """source/model need a restart of the pipeline; do it automatically if running."""
        if getattr(self.s, attr) == value:
            return
        setattr(self.s, attr, value)
        if self.engine.active:
            self._restart()

    def _restart(self):
        if self._restarting:
            return
        self._restarting = True

        def work():
            self.engine.stop(wait=True)
            self.engine.start()
            self._restarting = False

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ actions
    def _apply_fps(self):
        txt = self.v_fps.get().strip().lower()
        try:
            n = 0 if txt in ("", "unlimited", "0", "off") else max(1, min(1000, int(float(txt))))
        except ValueError:
            n = self.s.fps_limit
        self.s.fps_limit = n
        self.v_fps.set(str(n) if n else "Unlimited")

    def _toggle(self):
        if self.engine.active:
            self.engine.stop(wait=False)
        else:
            if not self.s.source:
                self.v_status.set("Pick a source first")
                return
            self._apply_fps()
            self.s.paused = False
            self.engine.start()

    def _save_clicked(self):
        import time
        self._apply_fps()
        self._save_settings()
        self.v_status.set("Settings saved - they load next time you open the panel")
        self._flash_until = time.time() + 2

    def _pause(self):
        self.s.paused = not self.s.paused

    def _poll(self):
        # reflect hotkey changes made in the preview window
        self._sync_guard = True
        try:
            for var in (self.v_strength, self.v_conv, self.v_temp, self.v_dsize):
                cur = getattr(self.s, var._attr)
                if abs(var.get() - cur) > 1e-6:
                    var.set(cur)
            for var in (self.v_half, self.v_swap, self.v_depth, self.v_prev, self.v_full,
                        self.v_hud, self.v_vcam):
                cur = getattr(self.s, var._attr)
                if bool(var.get()) != cur:
                    var.set(cur)
        finally:
            self._sync_guard = False

        import time
        e = self.engine
        running = e.active
        self.btn_go.configure(text="■  Stop" if running else "▶  Start",
                              style="Stop.TButton" if running else "Go.TButton")
        self.btn_pause.configure(text="Resume" if self.s.paused else "Pause",
                                 state="normal" if running else "disabled")
        if time.time() < self._flash_until:
            pass  # keep the "saved" message up briefly
        elif running and e.status.startswith("Running"):
            lim = f" / {self.s.fps_limit}" if self.s.fps_limit else ""
            size = f"  ·  {e.out_size[0]}×{e.out_size[1]}" if e.out_size else ""
            paused = "  ·  PAUSED" if self.s.paused else ""
            self.v_status.set(f"{e.fps:5.1f}{lim} fps  ·  {e.gpu_ms:4.1f} ms/frame{size}{paused}")
        else:
            self.v_status.set(e.status)
        self.root.after(250, self._poll)

    def _on_close(self):
        self.engine.stop(wait=True)
        self.root.destroy()


def main():
    if sys.platform == "win32":  # crisp text on high-DPI screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:  # noqa: BLE001
            pass
    root = tk.Tk()
    root.withdraw()
    splash = tk.Label(root, text="Loading sbs3d…")
    root.update()
    import sbs3d  # heavy import (torch) after the window system is up
    del splash
    root.deiconify()
    Panel(root, sbs3d)
    root.mainloop()


if __name__ == "__main__":
    main()
