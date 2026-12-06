//! Monitor and window capture through Windows Graphics Capture (the same API
//! OBS uses). Windows are captured even when other windows cover them.

use super::{Frame, FrameSlot, Source};
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::Duration;
use windows_capture::capture::{CaptureControl, Context, GraphicsCaptureApiHandler};
use windows_capture::frame::Frame as WgcFrame;
use windows_capture::graphics_capture_api::InternalCaptureControl;
use windows_capture::monitor::Monitor;
use windows_capture::settings::{
    ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings, MinimumUpdateIntervalSettings,
    SecondaryWindowSettings, Settings,
};
use windows_capture::window::Window;

type BoxErr = Box<dyn std::error::Error + Send + Sync>;
type ErrSlot = Arc<Mutex<Option<String>>>;

struct Flags {
    slot: Arc<FrameSlot>,
    is_window: bool,
    err: ErrSlot,
}

struct Handler {
    slot: Arc<FrameSlot>,
    is_window: bool,
    err: ErrSlot,
    buf: Vec<u8>,
}

impl GraphicsCaptureApiHandler for Handler {
    type Flags = Flags;
    type Error = BoxErr;

    fn new(ctx: Context<Self::Flags>) -> Result<Self, Self::Error> {
        let f = ctx.flags;
        Ok(Self { slot: f.slot, is_window: f.is_window, err: f.err, buf: Vec::new() })
    }

    fn on_frame_arrived(&mut self, frame: &mut WgcFrame, _c: InternalCaptureControl) -> Result<(), Self::Error> {
        if self.slot.busy() {
            return Ok(()); // engine still working on the previous frame
        }
        let fb = if self.is_window {
            match frame.buffer_without_title_bar() {
                Ok(b) => b,
                Err(_) => return Ok(()), // e.g. minimised: skip this frame
            }
        } else {
            frame.buffer()?
        };
        let (w, h) = (fb.width() as usize, fb.height() as usize);
        if w < 2 || h < 2 {
            return Ok(());
        }
        let rgba = fb.as_nopadding_buffer(&mut self.buf)[..w * h * 4].to_vec();
        self.slot.publish(Frame { width: w, height: h, rgba });
        Ok(())
    }

    fn on_closed(&mut self) -> Result<(), Self::Error> {
        *self.err.lock() = Some("The captured window was closed".into());
        Ok(())
    }
}

struct WgcSource {
    control: Option<CaptureControl<Handler, BoxErr>>,
    err: ErrSlot,
}

impl Source for WgcSource {
    fn stop(&mut self) {
        if let Some(c) = self.control.take() {
            let _ = c.stop();
        }
    }
    fn error(&self) -> Option<String> {
        if let Some(e) = self.err.lock().clone() {
            return Some(e);
        }
        if self.control.as_ref().is_some_and(|c| c.is_finished()) {
            return Some("Capture stopped".into());
        }
        None
    }
}

impl Drop for WgcSource {
    fn drop(&mut self) {
        self.stop();
    }
}

fn interval(max_fps: u32) -> MinimumUpdateIntervalSettings {
    if max_fps > 0 {
        MinimumUpdateIntervalSettings::Custom(Duration::from_secs_f64(1.0 / max_fps as f64))
    } else {
        MinimumUpdateIntervalSettings::Custom(Duration::from_millis(1))
    }
}

fn start<T>(item: T, is_window: bool, slot: Arc<FrameSlot>, max_fps: u32) -> anyhow::Result<Box<dyn Source>>
where
    T: TryInto<windows_capture::settings::GraphicsCaptureItemType> + Send + 'static,
{
    let err: ErrSlot = Arc::new(Mutex::new(None));
    let settings = Settings::new(
        item,
        CursorCaptureSettings::Default,
        DrawBorderSettings::WithoutBorder,
        SecondaryWindowSettings::Default,
        interval(max_fps),
        DirtyRegionSettings::Default,
        ColorFormat::Rgba8,
        Flags { slot, is_window, err: err.clone() },
    );
    let control = Handler::start_free_threaded(settings).map_err(|e| anyhow::anyhow!("Could not start capture: {e}"))?;
    Ok(Box::new(WgcSource { control: Some(control), err }))
}

pub fn open_monitor(index: usize, slot: Arc<FrameSlot>, max_fps: u32) -> anyhow::Result<Box<dyn Source>> {
    let m = Monitor::from_index(index.max(1)).map_err(|e| anyhow::anyhow!("Monitor {index} not found: {e}"))?;
    start(m, false, slot, max_fps)
}

pub fn open_window(title: &str, slot: Arc<FrameSlot>, max_fps: u32) -> anyhow::Result<Box<dyn Source>> {
    let w = Window::from_name(title)
        .or_else(|_| Window::from_contains_name(title))
        .map_err(|_| anyhow::anyhow!("No open window called \"{title}\" - press ⟳ to refresh the list"))?;
    start(w, true, slot, max_fps)
}

pub fn list_monitors() -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Ok(list) = Monitor::enumerate() {
        for (i, m) in list.iter().enumerate() {
            let idx = m.index().unwrap_or(i + 1);
            let size = match (m.width(), m.height()) {
                (Ok(w), Ok(h)) => format!("{w}×{h}"),
                _ => String::new(),
            };
            out.push((format!("Monitor {idx}  {size}"), format!("monitor:{}", i + 1)));
        }
    }
    if out.is_empty() {
        out.push(("Monitor 1".into(), "monitor:1".into()));
    }
    out
}

pub fn list_windows() -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Ok(list) = Window::enumerate() {
        for w in list {
            let Ok(t) = w.title() else { continue };
            let t = t.trim().to_string();
            if t.is_empty() || t.starts_with("sbs3d") || t == "Program Manager" {
                continue;
            }
            if !out.iter().any(|(l, _): &(String, String)| *l == t) {
                out.push((t.clone(), format!("window:{t}")));
            }
        }
    }
    out.sort_by_key(|(l, _)| l.to_lowercase());
    out
}
