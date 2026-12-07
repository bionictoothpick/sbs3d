//! The worker thread: capture -> depth -> stereo -> hand finished frames to
//! the UI. Settings are re-read every frame, so sliders act instantly.

use crate::capture::{self, FrameSlot};
use crate::depth::DepthModel;
use crate::settings::Settings;
use crate::stereo::{self, DepthNormalizer, StereoParams};
use eframe::egui;
use parking_lot::{Mutex, RwLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A finished frame for the output window: the source picture plus its
/// depth map. The stereo pair itself is drawn on the GPU by `gpu.rs`.
pub struct OutFrame {
    pub frame: Arc<capture::Frame>,
    /// a flat 1x1 map when the depth model isn't running
    pub depth: Arc<stereo::DepthMap>,
    pub has_depth: bool,
}

#[derive(Clone, Default)]
pub struct Stats {
    pub state: String,
    pub fps: f32,
    /// new frames per second coming from the source
    pub src_fps: f32,
    pub depth_ms: f32,
    pub src_size: (usize, usize),
    pub provider: String,
    pub error: Option<String>,
}

pub struct Shared {
    pub settings: RwLock<Settings>,
    pub output: Mutex<Option<OutFrame>>,
    pub stats: Mutex<Stats>,
}

pub struct Engine {
    pub shared: Arc<Shared>,
    running: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Engine {
    pub fn new(settings: Settings) -> Self {
        Self {
            shared: Arc::new(Shared {
                settings: RwLock::new(settings),
                output: Mutex::new(None),
                stats: Mutex::new(Stats { state: "Stopped".into(), ..Default::default() }),
            }),
            running: Arc::new(AtomicBool::new(false)),
            thread: None,
        }
    }

    pub fn active(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| !t.is_finished())
    }

    pub fn start(&mut self, ctx: Option<egui::Context>) {
        if self.active() {
            return;
        }
        self.stop();
        self.running.store(true, Ordering::SeqCst);
        let shared = self.shared.clone();
        let running = self.running.clone();
        self.thread = Some(std::thread::spawn(move || {
            shared.stats.lock().error = None;
            if let Err(e) = run(&shared, &running, ctx.as_ref()) {
                let mut st = shared.stats.lock();
                st.state = format!("Error: {e:#}");
                st.error = Some(format!("{e:#}"));
            } else {
                shared.stats.lock().state = "Stopped".into();
            }
            running.store(false, Ordering::SeqCst);
            if let Some(c) = &ctx {
                c.request_repaint();
            }
        }));
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Sleep until `t` with sub-millisecond accuracy (sleep, then spin the last bit).
pub fn wait_until(t: Instant) {
    loop {
        let now = Instant::now();
        if now >= t {
            return;
        }
        let rem = t - now;
        if rem > Duration::from_micros(2000) {
            std::thread::sleep(rem - Duration::from_micros(1500));
        } else {
            std::hint::spin_loop();
        }
    }
}

fn high_res_timer() {
    #[cfg(windows)]
    unsafe {
        windows::Win32::Media::timeBeginPeriod(1);
    }
}

// cache the model between Start/Stop so restarting is instant
static MODEL: Mutex<Option<(bool, DepthModel)>> = Mutex::new(None);

fn run(shared: &Shared, running: &AtomicBool, ctx: Option<&egui::Context>) -> anyhow::Result<()> {
    high_res_timer();
    let set_state = |s: &str| shared.stats.lock().state = s.to_string();
    let initial = shared.settings.read().clone();

    // the depth model is only loaded once something needs it (3D or depth outlines)
    let mut model_guard = MODEL.lock();
    let flat = Arc::new(stereo::DepthMap { width: 1, height: 1, data: vec![0.5] });
    let mut had_depth = false;

    set_state("Opening source...");
    let slot = FrameSlot::new();
    let cap_fps = if initial.fps_limit > 0 { initial.fps_limit } else { 0 };
    let mut source = capture::open(&initial.source, slot.clone(), cap_fps)?;
    set_state("Waiting for first frame...");

    let mut norm = DepthNormalizer::default();
    let mut seen = 0u64;
    let mut last_frame: Option<Arc<capture::Frame>> = None;
    let mut next = Instant::now();
    let mut frames = 0u32;
    let mut t_fps = Instant::now();
    let mut started = false;
    let mut seen_at_fps = 0u64;

    let result = (|| -> anyhow::Result<()> {
        while running.load(Ordering::Relaxed) {
            let s = shared.settings.read().clone();
            if s.needs_restart(&initial) {
                break; // UI restarts us with the new source
            }

            // ---- frame limiter
            if s.fps_limit > 0 {
                let period = Duration::from_secs_f64(1.0 / s.fps_limit as f64);
                next += period;
                let now = Instant::now();
                if next + period < now {
                    next = now; // fell behind: don't try to catch up
                }
                wait_until(next);
            }

            // ---- get a frame (re-use the last one while paused)
            let frame = if s.paused && last_frame.is_some() {
                if s.fps_limit == 0 {
                    std::thread::sleep(Duration::from_millis(15));
                }
                last_frame.clone().unwrap()
            } else {
                match slot.wait_newer(seen, Duration::from_millis(200)) {
                    Some((n, f)) => {
                        seen = n;
                        last_frame = Some(f.clone());
                        f
                    }
                    None => {
                        if let Some(e) = source.error() {
                            anyhow::bail!(e);
                        }
                        continue;
                    }
                }
            };
            if !started {
                started = true;
                set_state("Running");
            }

            // ---- depth (skipped entirely when nothing uses it)
            let t0 = Instant::now();
            let depth = if s.needs_depth() {
                if model_guard.as_ref().map(|m| m.0) != Some(s.use_gpu) {
                    *model_guard = None;
                    set_state("Loading depth model...");
                    *model_guard = Some((s.use_gpu, DepthModel::load(s.use_gpu)?));
                    set_state("Running");
                }
                let model = &mut model_guard.as_mut().unwrap().1;
                if !had_depth {
                    norm = DepthNormalizer::default();
                }
                let raw = model.run(&frame, s.depth_size)?;
                let d = norm.process(raw, s.temporal, s.edge_fix);
                if shared.stats.lock().provider != model.provider {
                    shared.stats.lock().provider = model.provider.clone();
                }
                Some(Arc::new(d))
            } else {
                shared.stats.lock().provider = "depth off".into();
                None
            };
            had_depth = depth.is_some();
            let t1 = Instant::now();

            let size = (frame.width, frame.height);
            let has_depth = depth.is_some();
            let depth = depth.unwrap_or_else(|| flat.clone());
            *shared.output.lock() = Some(OutFrame { frame, depth, has_depth });
            if let Some(c) = ctx {
                c.request_repaint_of(egui::ViewportId::ROOT);
            }

            // ---- stats
            frames += 1;
            let mut st = shared.stats.lock();
            let a = 0.1;
            let dm = (t1 - t0).as_secs_f32() * 1000.0;
            st.depth_ms = if !has_depth {
                0.0
            } else if st.depth_ms == 0.0 {
                dm
            } else {
                st.depth_ms * (1.0 - a) + dm * a
            };
            st.src_size = size;
            let el = t_fps.elapsed().as_secs_f32();
            if el >= 0.5 {
                st.fps = frames as f32 / el;
                st.src_fps = (seen - seen_at_fps) as f32 / el;
                seen_at_fps = seen;
                frames = 0;
                t_fps = Instant::now();
            }
        }
        Ok(())
    })();
    source.stop();
    *shared.output.lock() = None;
    result
}

/// `sbs3d.exe --selftest`: loads the runtime + model, runs a few frames of a
/// test pattern and writes the result to selftest.log. Used by the build.
pub fn selftest() -> anyhow::Result<String> {
    let mut log = String::new();
    let t = Instant::now();
    let use_gpu = !std::env::args().any(|a| a == "--cpu");
    let mut model = DepthModel::load(use_gpu)?;
    log += &format!("model loaded on {} in {:.0} ms\n", model.provider, t.elapsed().as_secs_f32() * 1000.0);
    let frame = capture::test_frame(1280, 720, 40);
    let mut norm = DepthNormalizer::default();
    for i in 0..3 {
        let t0 = Instant::now();
        let raw = model.run(&frame, 518)?;
        let d = norm.process(raw, 0.3, true);
        let t1 = Instant::now();
        let p = StereoParams { strength: 0.035, convergence: 0.35, half: false, swap: false, show_depth: false, anaglyph: 0, mono: false };
        let (w, h, px) = stereo::render(&frame.rgba, frame.width, frame.height, &d, &p);
        anyhow::ensure!(px.len() == w * h && w == 2560 && h == 720, "bad output size");
        let (mn, mx) = d.data.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        anyhow::ensure!(mx > mn, "depth map is flat");
        log += &format!(
            "run {i}: depth {}x{} in {:.1} ms (range {mn:.2}..{mx:.2}), stereo {w}x{h} in {:.1} ms\n",
            d.width,
            d.height,
            (t1 - t0).as_secs_f32() * 1000.0,
            t1.elapsed().as_secs_f32() * 1000.0
        );
    }
    log += "SELFTEST OK\n";
    Ok(log)
}
