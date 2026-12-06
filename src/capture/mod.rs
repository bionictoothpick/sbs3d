//! Frame sources. Every source runs on its own thread and drops its newest
//! frame into a [`FrameSlot`]; the engine always takes the latest one, so a
//! slow consumer never builds up lag.

use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[cfg(windows)]
mod mf;
#[cfg(windows)]
mod wgc;

/// Tightly packed RGBA8, top row first.
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

#[derive(Default)]
pub struct FrameSlot {
    inner: Mutex<(u64, Option<Arc<Frame>>)>,
    cv: Condvar,
    /// a published frame hasn't been picked up yet
    unread: AtomicBool,
}

impl FrameSlot {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn publish(&self, f: Frame) {
        let mut g = self.inner.lock();
        g.0 += 1;
        g.1 = Some(Arc::new(f));
        self.unread.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    /// True while the engine hasn't taken the last frame yet. Screen capture
    /// skips its (expensive) GPU read-back until the engine is ready.
    pub fn busy(&self) -> bool {
        self.unread.load(Ordering::Acquire)
    }

    /// Wait for a frame newer than `seen` (up to `timeout`).
    pub fn wait_newer(&self, seen: u64, timeout: Duration) -> Option<(u64, Arc<Frame>)> {
        let mut g = self.inner.lock();
        if g.0 <= seen {
            self.cv.wait_for(&mut g, timeout);
        }
        if g.0 > seen {
            self.unread.store(false, Ordering::Release);
            g.1.clone().map(|f| (g.0, f))
        } else {
            None
        }
    }
}

/// A running source. Dropping it stops the capture.
pub trait Source: Send {
    fn stop(&mut self);
    /// Set when the source ended or failed; the message is shown in the panel.
    fn error(&self) -> Option<String> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Monitor,
    Window,
    Webcam,
    File,
}

impl SourceKind {
    pub const ALL: [SourceKind; 4] =
        [SourceKind::Monitor, SourceKind::Window, SourceKind::Webcam, SourceKind::File];

    pub fn label(self) -> &'static str {
        match self {
            SourceKind::Monitor => "Monitor",
            SourceKind::Window => "Window",
            SourceKind::Webcam => "Webcam",
            SourceKind::File => "Video file",
        }
    }

    pub fn of(spec: &str) -> SourceKind {
        match spec.split_once(':').map(|p| p.0).unwrap_or("") {
            "window" => SourceKind::Window,
            "camera" => SourceKind::Webcam,
            "file" => SourceKind::File,
            _ => SourceKind::Monitor,
        }
    }
}

/// (label shown in the panel, source spec)
pub fn list(kind: SourceKind) -> Vec<(String, String)> {
    #[cfg(windows)]
    {
        match kind {
            SourceKind::Monitor => wgc::list_monitors(),
            SourceKind::Window => wgc::list_windows(),
            SourceKind::Webcam => mf::list_webcams(),
            SourceKind::File => Vec::new(),
        }
    }
    #[cfg(not(windows))]
    {
        match kind {
            SourceKind::Monitor => vec![("Test pattern".into(), "monitor:1".into())],
            _ => Vec::new(),
        }
    }
}

pub fn open(spec: &str, slot: Arc<FrameSlot>, max_fps: u32) -> anyhow::Result<Box<dyn Source>> {
    let (kind, arg) = spec.split_once(':').unwrap_or((spec, ""));
    #[cfg(windows)]
    {
        match kind {
            "monitor" => wgc::open_monitor(arg.parse().unwrap_or(1), slot, max_fps),
            "window" => wgc::open_window(arg, slot, max_fps),
            "camera" => mf::open_webcam(arg.parse().unwrap_or(0), slot),
            "file" => mf::open_file(arg, slot),
            "test" => Ok(Box::new(TestPattern::start(slot, 1280, 720))),
            _ => anyhow::bail!("Unknown source '{spec}'"),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (kind, arg, max_fps);
        Ok(Box::new(TestPattern::start(slot, 1280, 720)))
    }
}

/// Moving shapes; used by the self-test and on non-Windows builds.
pub struct TestPattern {
    running: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl TestPattern {
    pub fn start(slot: Arc<FrameSlot>, w: usize, h: usize) -> Self {
        let running = Arc::new(AtomicBool::new(true));
        let r = running.clone();
        let thread = std::thread::spawn(move || {
            let mut t = 0usize;
            while r.load(Ordering::Relaxed) {
                slot.publish(test_frame(w, h, t));
                t += 1;
                std::thread::sleep(Duration::from_millis(16));
            }
        });
        Self { running, thread: Some(thread) }
    }
}

pub fn test_frame(w: usize, h: usize, t: usize) -> Frame {
    let mut rgba = vec![0u8; w * h * 4];
    let cx = (t * 4 % w) as i64;
    let cy = (h / 2) as i64;
    let r = (h / 5) as i64;
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            let checker = ((x / 40 + y / 40) % 2) as u8 * 60 + 40;
            let (dx, dy) = (x as i64 - cx, y as i64 - cy);
            let inside = dx * dx + dy * dy < r * r;
            rgba[i] = if inside { 230 } else { checker };
            rgba[i + 1] = if inside { 120 } else { checker };
            rgba[i + 2] = if inside { 40 } else { checker + 30 };
            rgba[i + 3] = 255;
        }
    }
    Frame { width: w, height: h, rgba }
}

impl Source for TestPattern {
    fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for TestPattern {
    fn drop(&mut self) {
        self.stop();
    }
}
