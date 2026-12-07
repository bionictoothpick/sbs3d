# sbs3d

Real-time 2D → 3D converter for Windows. Point it at a monitor, a window, a webcam or a video file, and it outputs live stereo 3D: side-by-side for VR headsets, 3D TVs, XR glasses or cross-eye viewing, or anaglyph for red/cyan, green/magenta or amber/blue glasses.

## Download

Get **sbs3d-windows-x64.zip** from the latest [Release](../../releases/latest). Unzip it anywhere and run `sbs3d.exe`. There's nothing to install. Keep these files together:

| File | What it is |
|---|---|
| `sbs3d.exe` | the app (control panel + output window) |
| `onnxruntime.dll`, `DirectML.dll` | GPU inference runtime (Microsoft) |
| `depth_anything_v2_small.onnx` | depth model (Apache-2.0) |

## How it works

1. **Capture**: Windows Graphics Capture for monitors and windows (windows can be covered by other windows), and Media Foundation for webcams and video files (hardware decoding).
2. **Depth**: Depth Anything V2 Small on the GPU through ONNX Runtime + DirectML. It works on any DirectX 12 GPU and falls back to the CPU otherwise.
3. **Stabilize**: smoothed depth range, optional frame blending, and edge clean-up.
4. **3D**: a WGSL shader builds both eye views on the GPU and draws them straight into the output window.

## Controls

- **Source**: Monitor / Window / Webcam / Video file, with ⟳ to refresh.
- **3D**: depth strength, convergence (which depth sits on the screen), smoothing, clean edges.
- **Depth model**: detail (lower is faster), GPU on/off.
- **Output**: mode (side-by-side or one of three anaglyph colour pairs, using Dubois colour matrices for less ghosting), half SBS, swap eyes, depth-map view, fullscreen, HUD. The output window shows while it's running, and closing it stops the conversion.
- **Cartoon**: an optional cartoon look drawn on the GPU before the 3D step, so both eyes match. It has sliders for colour bands, outline thickness, smoothing and colour boost, plus presets (Cel shade, Comic, Soft anime, Poster). Outlines follow both picture edges and depth edges, so object outlines stay clean. It costs well under 1 ms per frame.
- **Frame limiter**: presets or any custom number. Pacing is precise, so frames stay even.
- **Start / Stop, Pause, Save settings**: settings (cartoon sliders included) are only saved when you click Save.

Keys in the output window: `+`/`-` strength, `[`/`]` convergence, `A` cycle side-by-side / anaglyph modes, `C` cartoon on/off, `H` half SBS, `S` swap, `D` depth view, `F`/`F11` fullscreen, `P` pause, `Esc` leaves fullscreen or stops (so does closing the output window).

To use the output in OBS or other apps, capture the **sbs3d output** window with OBS's Window Capture.

## Building

GitHub Actions builds every push to `main` (see `.github/workflows/build.yml`). To build locally:

```
cargo build --release
```

Then put `onnxruntime.dll`, `DirectML.dll` and the model next to the exe.

The `python/` folder holds the earlier Python/PyTorch (CUDA) version.
