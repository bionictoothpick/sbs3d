# sbs3d — real-time 2D → 3D side-by-side

Turns any 2D picture (your desktop, a game, a video player, a webcam or a video file) into stereo 3D side-by-side output, live, on an NVIDIA GPU.

## How it works

1. **Capture** on its own thread (DXGI desktop duplication through `dxcam`, or OpenCV for webcams and files). It always uses the newest frame, so lag doesn't build up.
2. **Depth**: Depth Anything V2 (a ViT model) runs in FP16 on CUDA and gives a relative depth map for each frame.
3. **Stabilize**: the depth range is smoothed over time so the 3D doesn't "breathe", and there's optional frame-to-frame smoothing to cut flicker.
4. **Stereo warp on the GPU**: one batched `grid_sample` builds both eyes at once. Foreground edges are dilated slightly so objects don't smear into the background.
5. **Output**: Full SBS (2× width) or Half SBS (same width), sent to a window, fullscreen, and/or a virtual camera.

## Setup (Windows)

1. Install Python 3.11 or 3.12.
2. Put this folder at `C:\ai\sbs3d` and double-click `setup.bat`. It installs the CUDA 12.8 PyTorch build, which RTX 50-series cards need.
3. Double-click `run.bat`. The first Start downloads the model, about 100 MB.

## Usage

Double-click **run.bat** to open the control panel:

- **Source**: Monitor, Window, Webcam or Video file. ⟳ refreshes the window list. Changing the source while it's running restarts the pipeline automatically.
- **3D**: depth strength, convergence and smoothing sliders, all live.
- **Depth model**: small, base or large, plus a Detail slider (lower is faster).
- **Output**: Half SBS, swap eyes, depth map view, preview window, fullscreen, HUD, virtual camera.
- **Frame limiter**: Unlimited or 24/30/48/60/72/90/120/144, or type any number. It uses precise timing, so pacing stays even.
- **Start/Stop, Pause, Save settings**: settings are only saved when you click Save, and they load the next time you open the panel.
- **Status bar**: live fps, GPU time per frame (your headroom) and output size.

The hotkeys still work in the preview window, and the panel follows them: `+`/`-` strength, `[`/`]` convergence, `h` half SBS, `s` swap, `d` depth, `f` fullscreen, `p` pause, `q` stop.

For command-line use without the panel, use `cli.bat` (see the examples inside it, or run `cli.bat --help`).

Don't capture the same monitor that's showing the preview, or you'll get an infinite mirror.

## Viewing

- **VR headset**: use Virtual Desktop / Bigscreen / Skybox in SBS mode on the fullscreen window, or use the virtual camera.
- **3D TV / XREAL-type glasses**: use `--half --fullscreen` on the TV's screen and set the TV to SBS.
- **No hardware**: use `--swap` and cross your eyes.

## Tuning

- `--strength 0.02–0.06`: start around 0.035. Higher means more depth but more edge stretching.
- `--convergence`: 0 makes everything pop out of the screen; around 0.5 splits the scene in front of and behind it.
- `--temporal 0–0.6`: higher means less flicker but some ghosting on fast motion.
- `--compile`: tries `torch.compile` for extra speed. It needs Triton, which on Windows is `pip install triton-windows`.

The `small` model is Apache-2.0. The `base` and `large` models are non-commercial only.
