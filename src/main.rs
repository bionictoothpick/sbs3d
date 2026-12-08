#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
//! sbs3d - real-time 2D -> 3D side-by-side converter.

mod capture;
mod depth;
mod engine;
mod gpu;
mod settings;
mod stereo;

use capture::SourceKind;
use eframe::egui::{self, Color32, Key, RichText, ViewportBuilder, ViewportCommand, ViewportId};
use engine::Engine;
use settings::Settings;
use std::time::{Duration, Instant};

const FPS_PRESETS: [u32; 9] = [0, 24, 30, 48, 60, 72, 90, 120, 144];
const ACCENT: Color32 = Color32::from_rgb(76, 195, 138);

fn main() {
    if std::env::args().any(|a| a == "--selftest") {
        let (code, text) = match engine::selftest() {
            Ok(log) => (0, log),
            Err(e) => (1, format!("SELFTEST FAILED: {e:#}\n")),
        };
        let _ = std::fs::write(settings::app_dir().join("selftest.log"), &text);
        print!("{text}");
        std::process::exit(code);
    }

    let mut options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("sbs3d - 2D to 3D")
            .with_inner_size([800.0, 600.0])
            .with_min_inner_size([640.0, 480.0]),
        ..Default::default()
    };
    // no vsync: the frame limiter does the pacing, and two vsynced windows
    // would halve the frame rate
    options.wgpu_options.surface.present_mode = eframe::wgpu::PresentMode::AutoNoVsync;
    let _ = eframe::run_native("sbs3d", options, Box::new(|cc| Ok(Box::new(App::new(cc)))));
}

struct App {
    s: Settings,
    engine: Engine,
    kind: SourceKind,
    items: Vec<(String, String)>,
    /// latest frame + depth map (drawn by the GPU shader)
    current: Option<engine::OutFrame>,
    new_upload: bool,
    gpu_ok: bool,
    /// CPU fallback when the wgpu renderer isn't available
    texture: Option<egui::TextureHandle>,
    applied_fullscreen: Option<bool>,
    flash: Option<(String, Instant)>,
    want_running: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.selection.bg_fill = ACCENT.gamma_multiply(0.6);
        cc.egui_ctx.set_visuals(visuals);
        let gpu_ok = gpu::init(cc);
        Self::with(Settings::load(), gpu_ok)
    }

    fn with(s: Settings, gpu_ok: bool) -> Self {
        let kind = SourceKind::of(&s.source);
        let mut app = Self {
            engine: Engine::new(s.clone()),
            s,
            kind,
            items: Vec::new(),
            current: None,
            new_upload: false,
            gpu_ok,
            texture: None,
            applied_fullscreen: None,
            flash: None,
            want_running: false,
        };
        app.refresh_items();
        app
    }

    fn refresh_items(&mut self) {
        self.items = capture::list(self.kind);
        if self.kind == SourceKind::File && SourceKind::of(&self.s.source) == SourceKind::File {
            let path = self.s.source[5..].to_string();
            let name = std::path::Path::new(&path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or(path.clone());
            self.items = vec![(name, self.s.source.clone())];
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        *self.engine.shared.settings.write() = self.s.clone();
        self.engine.start(Some(ctx.clone()));
        self.want_running = true;
    }

    fn stop(&mut self) {
        self.want_running = false;
        self.engine.stop();
        self.current = None;
        self.texture = None;
    }

    fn flash(&mut self, msg: impl Into<String>) {
        self.flash = Some((msg.into(), Instant::now()));
    }

    // ------------------------------------------------------------------ panel
    fn left_column(&mut self, ui: &mut egui::Ui) {
        section(ui, "Source", |ui| {
            ui.horizontal(|ui| {
                let before = self.kind;
                egui::ComboBox::from_id_salt("kind")
                    .selected_text(self.kind.label())
                    .width(110.0)
                    .show_ui(ui, |ui| {
                        for k in SourceKind::ALL {
                            ui.selectable_value(&mut self.kind, k, k.label());
                        }
                    });
                if self.kind != before {
                    self.refresh_items();
                    if let Some((_, spec)) = self.items.first() {
                        self.s.source = spec.clone();
                    }
                }
                let current = self
                    .items
                    .iter()
                    .find(|(_, spec)| *spec == self.s.source)
                    .map(|(l, _)| l.clone())
                    .unwrap_or_else(|| "(choose)".into());
                egui::ComboBox::from_id_salt("item")
                    .selected_text(truncate(&current, 34))
                    .width(190.0)
                    .show_ui(ui, |ui| {
                        for (label, spec) in &self.items {
                            ui.selectable_value(&mut self.s.source, spec.clone(), truncate(label, 60));
                        }
                    });
                if self.kind == SourceKind::File {
                    if ui.button("Browse…").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Video", &["mp4", "mkv", "avi", "mov", "webm", "m4v", "wmv"])
                            .pick_file()
                        {
                            self.s.source = format!("file:{}", p.display());
                            self.refresh_items();
                        }
                    }
                } else if ui.button("⟳").on_hover_text("Refresh list").clicked() {
                    self.refresh_items();
                }
            });
            let tip = match self.kind {
                SourceKind::Monitor => "Show the 3D on a different monitor than the one you capture.",
                SourceKind::Window => "Works even when the window is covered by other windows.",
                SourceKind::Webcam => "Uses the camera's best mode up to 1080p.",
                SourceKind::File => "Plays at the video's own speed and loops.",
            };
            ui.label(RichText::new(tip).weak().small());
        });

        section(ui, "3D", |ui| {
            ui.checkbox(&mut self.s.stereo, RichText::new("3D on").strong())
                .on_hover_text("Off = effects only. The depth model then isn't loaded or run (unless depth outlines are on).");
            ui.add_enabled_ui(self.s.stereo, |ui| {
                slider(ui, "Depth strength", &mut self.s.strength, 0.0..=0.10, 3, None);
                slider(
                    ui,
                    "Convergence",
                    &mut self.s.convergence,
                    0.0..=1.0,
                    2,
                    Some("0 = everything pops out · 1 = everything behind the screen"),
                );
                slider(
                    ui,
                    "Smoothing",
                    &mut self.s.temporal,
                    0.0..=0.9,
                    2,
                    Some("less flicker  ↔  less ghosting on fast motion"),
                );
                ui.checkbox(&mut self.s.edge_fix, "Clean object edges");
            });
        });

        section(ui, "Output", |ui| {
            ui.add_enabled_ui(self.s.stereo, |ui| {
                ui.horizontal(|ui| {
                    ui.label("3D mode");
                    egui::ComboBox::from_id_salt("mode")
                        .selected_text(stereo::ANAGLYPH_NAMES[self.s.anaglyph.min(3) as usize])
                        .width(200.0)
                        .show_ui(ui, |ui| {
                            for (i, name) in stereo::ANAGLYPH_NAMES.iter().enumerate() {
                                ui.selectable_value(&mut self.s.anaglyph, i as u8, *name);
                            }
                        })
                        .response
                        .on_hover_text("Anaglyph = colour-filter glasses. The left lens is the first colour; if depth looks inside-out, tick Swap eyes.");
                });
            });
            egui::Grid::new("out").num_columns(2).spacing([24.0, 4.0]).show(ui, |ui| {
                ui.add_enabled(
                    self.s.stereo && self.s.anaglyph == 0,
                    egui::Checkbox::new(&mut self.s.half, "Half SBS (3D TVs)"),
                );
                ui.add_enabled(self.s.stereo, egui::Checkbox::new(&mut self.s.swap, "Swap eyes (cross-eye)"));
                ui.end_row();
                ui.add_enabled(self.s.stereo, egui::Checkbox::new(&mut self.s.show_depth, "Show depth map"));
                ui.checkbox(&mut self.s.fullscreen, "Fullscreen");
                ui.end_row();
                ui.checkbox(&mut self.s.hud, "HUD on output");
                ui.end_row();
            });
        });

        section(ui, "Frame limiter", |ui| {
            ui.horizontal(|ui| {
                ui.label("Max FPS");
                let label = |v: u32| if v == 0 { "Unlimited".to_string() } else { v.to_string() };
                egui::ComboBox::from_id_salt("fps")
                    .selected_text(label(self.s.fps_limit))
                    .width(90.0)
                    .show_ui(ui, |ui| {
                        for v in FPS_PRESETS {
                            ui.selectable_value(&mut self.s.fps_limit, v, label(v));
                        }
                    });
                ui.label("custom");
                ui.add(egui::DragValue::new(&mut self.s.fps_limit).range(0..=1000).speed(1));
            });
            ui.label(RichText::new("Lower = less GPU load and steadier pacing. 0 = unlimited.").weak().small());
        });
    }

    fn right_column(&mut self, ui: &mut egui::Ui) {
        section(ui, "Effects", |ui| {
            ui.checkbox(&mut self.s.fx, RichText::new("Effects on").strong());
            ui.add_enabled_ui(self.s.fx && self.gpu_ok, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Presets");
                    let current = self.s.matching_fx_preset();
                    for (i, p) in settings::FX_PRESETS.iter().enumerate() {
                        if ui.selectable_label(current == Some(i), p.name).clicked() {
                            self.s.apply_fx_preset(i);
                        }
                    }
                });
                slider(ui, "Brush strokes", &mut self.s.fx_brush, 0.0..=8.0, 1, None);
                ui.horizontal(|ui| {
                    ui.add_sized([110.0, 18.0], egui::Label::new("Colour bands"));
                    ui.add(egui::Slider::new(&mut self.s.fx_bands, 0..=16));
                });
                slider(ui, "Ink lines", &mut self.s.fx_lines, 0.0..=3.0, 2, None);
                slider(ui, "Colour", &mut self.s.fx_colour, 0.0..=2.0, 2, None);
                slider(ui, "Colour fill", &mut self.s.fx_fill, 0.0..=1.0, 2, None);
                slider(ui, "Halftone dots", &mut self.s.fx_halftone, 0.0..=1.0, 2, None);
                slider(ui, "Paper", &mut self.s.fx_paper, 0.0..=1.0, 2, None);
                ui.label(
                    RichText::new("0 turns a stage off completely · Colour 0 = black & white · Fill 0 = lines only")
                        .weak()
                        .small(),
                );
                ui.checkbox(&mut self.s.fx_depth_lines, "Depth outlines (object edges from the depth model)");
                ui.checkbox(&mut self.s.fx_half_res, "Half resolution (much faster for big brushes)");
            });
            if !self.gpu_ok {
                ui.label(RichText::new("Needs the GPU renderer - not available on this PC").weak().small());
            }
        });



        section(ui, "Depth model", |ui| {
            if !self.s.needs_depth() {
                ui.label(RichText::new("Not running - nothing is using depth right now.").weak().small());
            }
            ui.horizontal(|ui| {
                ui.label("Detail");
                let mut v = self.s.depth_size as f32;
                ui.add(egui::Slider::new(&mut v, 196.0..=812.0).step_by(14.0).suffix(" px"));
                self.s.depth_size = v as u32;
            });
            ui.label(RichText::new("lower = faster · higher = sharper depth edges").weak().small());
            ui.checkbox(&mut self.s.use_gpu, "Use GPU (DirectML)");
        });

        ui.add_space(4.0);
        ui.label(
            RichText::new("Keys in output window: +/- strength · [ ] convergence · T 3D · C effects · A anaglyph · H half · S swap · D depth · F fullscreen · P pause · Esc stop")
                .weak()
                .small(),
        );
    }

    fn panel(&mut self, ui: &mut egui::Ui) {
        let running = self.engine.active();

        // two columns so everything fits in an 800 x 600 window
        ui.columns(2, |cols| {
            self.left_column(&mut cols[0]);
            self.right_column(&mut cols[1]);
        });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let (text, color) = if running || self.want_running {
                ("■  Stop", Color32::from_rgb(217, 83, 79))
            } else {
                ("▶  Start", ACCENT)
            };
            let b = egui::Button::new(RichText::new(text).strong().size(16.0).color(Color32::BLACK))
                .fill(color)
                .min_size(egui::vec2(110.0, 34.0));
            if ui.add(b).clicked() {
                if running || self.want_running {
                    self.stop();
                } else {
                    let ctx = ui.ctx().clone();
                    self.start(&ctx);
                }
            }
            let pause = if self.s.paused { "Resume" } else { "Pause" };
            if ui.add_enabled(running, egui::Button::new(pause).min_size(egui::vec2(80.0, 34.0))).clicked() {
                self.s.paused = !self.s.paused;
            }
            if ui.add(egui::Button::new("Save settings").min_size(egui::vec2(110.0, 34.0))).clicked() {
                match self.s.save() {
                    Ok(()) => self.flash("Settings saved - they load next time"),
                    Err(e) => self.flash(format!("Could not save: {e}")),
                }
            }
        });

        // ---- status bar
        ui.add_space(8.0);
        let st = self.engine.shared.stats.lock().clone();
        let text = if let Some((m, t)) = &self.flash {
            if t.elapsed() < Duration::from_secs(2) {
                m.clone()
            } else {
                self.flash = None;
                String::new()
            }
        } else {
            String::new()
        };
        let text = if !text.is_empty() {
            text
        } else if running && st.state == "Running" {
            let lim = if self.s.fps_limit > 0 { format!(" / {}", self.s.fps_limit) } else { String::new() };
            format!(
                "{:.1}{lim} fps (source {:.0}) · depth {:.1} ms · {}×{} {} · {}{}",
                st.fps,
                st.src_fps,
                st.depth_ms,
                st.src_size.0 * if !self.s.stereo || self.s.half || self.s.anaglyph > 0 { 1 } else { 2 },
                st.src_size.1,
                mode_tag(&self.s),
                if st.provider.starts_with("CPU - ") { "CPU (GPU unavailable - hover for why)" } else { st.provider.as_str() },
                if self.s.paused { " · PAUSED" } else { "" }
            )
        } else {
            st.state.clone()
        };
        egui::Frame::new()
            .fill(ui.visuals().extreme_bg_color)
            .inner_margin(6.0)
            .corner_radius(4.0)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(text).monospace()).on_hover_text(st.provider.clone());
            });
    }

    // ------------------------------------------------------------------ output window
    fn output_window(&mut self, ctx: &egui::Context) {
        if let Some(f) = self.engine.shared.output.lock().take() {
            self.current = Some(f);
            self.new_upload = true;
        }
        let Some(cur) = &self.current else { return };
        let (fw, fh) = (cur.frame.width, cur.frame.height);
        let single = !self.s.stereo || self.s.half || (self.s.anaglyph > 0 && !self.s.show_depth);
        let (tw, th) = if single { (fw, fh) } else { (fw * 2, fh) };

        // what to draw this pass
        let gpu_cb = if self.gpu_ok {
            let upload = if self.new_upload { Some((cur.frame.clone(), cur.depth.clone(), cur.has_depth)) } else { None };
            Some(gpu::StereoCallback {
                upload,
                params: gpu::Params {
                    strength: self.s.strength,
                    convergence: self.s.convergence,
                    swap: self.s.swap,
                    show_depth: self.s.show_depth,
                    anaglyph: self.s.anaglyph,
                    mono: !self.s.stereo,
                    fx: self.s.fx.then_some(gpu::FxParams {
                        brush: self.s.fx_brush,
                        bands: self.s.fx_bands,
                        lines: self.s.fx_lines,
                        colour: self.s.fx_colour,
                        fill: self.s.fx_fill,
                        halftone: self.s.fx_halftone,
                        paper: self.s.fx_paper,
                        depth_lines: self.s.fx_depth_lines,
                        half_res: self.s.fx_half_res,
                    }),
                },
            })
        } else {
            let p = stereo::StereoParams {
                strength: self.s.strength,
                convergence: self.s.convergence,
                half: self.s.half,
                swap: self.s.swap,
                show_depth: self.s.show_depth,
                anaglyph: self.s.anaglyph,
                mono: !self.s.stereo,
            };
            let (w, h, px) = stereo::render(&cur.frame.rgba, fw, fh, &cur.depth, &p);
            let img = egui::ColorImage::new([w, h], px);
            match &mut self.texture {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => self.texture = Some(ctx.load_texture("sbs", img, egui::TextureOptions::LINEAR)),
            }
            None
        };
        self.new_upload = false;
        let mut gpu_cb = gpu_cb;
        let tex = self.texture.clone();

        let st = self.engine.shared.stats.lock().clone();
        let id = ViewportId::from_hash_of("sbs3d-output");
        let scale = (1600.0 / tw as f32).min(1.0);
        let builder = ViewportBuilder::default()
            .with_title("sbs3d output")
            .with_inner_size([tw as f32 * scale, th as f32 * scale]);

        let mut close = false;
        let mut stop = false;
        ctx.show_viewport_immediate(id, builder, |ui, _class| {
            let vctx = ui.ctx().clone();
            if self.applied_fullscreen != Some(self.s.fullscreen) {
                vctx.send_viewport_cmd(ViewportCommand::Fullscreen(self.s.fullscreen));
                self.applied_fullscreen = Some(self.s.fullscreen);
            }
            if vctx.input(|i| i.viewport().close_requested()) {
                close = true;
            }
            vctx.input(|i| {
                let s = &mut self.s;
                if i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals) {
                    s.strength = (s.strength + 0.005).min(0.10);
                }
                if i.key_pressed(Key::Minus) {
                    s.strength = (s.strength - 0.005).max(0.0);
                }
                if i.key_pressed(Key::CloseBracket) {
                    s.convergence = (s.convergence + 0.05).min(1.0);
                }
                if i.key_pressed(Key::OpenBracket) {
                    s.convergence = (s.convergence - 0.05).max(0.0);
                }
                if i.key_pressed(Key::H) {
                    s.half = !s.half;
                }
                if i.key_pressed(Key::S) {
                    s.swap = !s.swap;
                }
                if i.key_pressed(Key::A) {
                    s.anaglyph = (s.anaglyph + 1) % 4;
                }
                if i.key_pressed(Key::C) {
                    s.fx = !s.fx;
                }
                if i.key_pressed(Key::T) {
                    s.stereo = !s.stereo;
                }
                if i.key_pressed(Key::D) {
                    s.show_depth = !s.show_depth;
                }
                if i.key_pressed(Key::P) {
                    s.paused = !s.paused;
                }
                if i.key_pressed(Key::F) || i.key_pressed(Key::F11) {
                    s.fullscreen = !s.fullscreen;
                }
                if i.key_pressed(Key::Escape) {
                    if s.fullscreen {
                        s.fullscreen = false;
                    } else {
                        stop = true;
                    }
                }
            });

            egui::CentralPanel::default().frame(egui::Frame::new().fill(Color32::BLACK)).show(ui, |ui| {
                let avail = ui.max_rect();
                let aspect = tw as f32 / th as f32;
                let (w, h) = if avail.width() / avail.height() > aspect {
                    (avail.height() * aspect, avail.height())
                } else {
                    (avail.width(), avail.width() / aspect)
                };
                let rect = egui::Rect::from_center_size(avail.center(), egui::vec2(w, h));
                if let Some(cb) = gpu_cb.take() {
                    ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(rect, cb));
                } else if let Some(tex) = &tex {
                    ui.painter().image(
                        tex.id(),
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                if self.s.hud && !self.s.fullscreen {
                    let lim = if self.s.fps_limit > 0 { format!("/{}", self.s.fps_limit) } else { String::new() };
                    let hud = format!(
                        "{:.1}{lim} fps   str {:.3}   conv {:.2}   {}{}{}{}",
                        st.fps,
                        self.s.strength,
                        self.s.convergence,
                        mode_tag(&self.s),
                        if self.s.fx && self.gpu_ok { "   FX" } else { "" },
                        if self.s.swap { "   SWAP" } else { "" },
                        if self.s.paused { "   PAUSED" } else { "" }
                    );
                    let pos = avail.min + egui::vec2(10.0, 8.0);
                    let font = egui::FontId::monospace(15.0);
                    ui.painter().text(pos + egui::vec2(1.0, 1.0), egui::Align2::LEFT_TOP, &hud, font.clone(), Color32::BLACK);
                    ui.painter().text(pos, egui::Align2::LEFT_TOP, &hud, font, Color32::from_rgb(90, 255, 140));
                }
            });
        });
        if close || stop {
            self.stop();
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // push panel changes to the engine; restart if source / GPU changed
        let restart = self.engine.shared.settings.read().needs_restart(&self.s);
        *self.engine.shared.settings.write() = self.s.clone();
        if self.want_running && restart {
            self.engine.stop();
            self.engine.start(Some(ctx.clone()));
        }
        if self.want_running && !self.engine.active() && self.engine.shared.stats.lock().error.is_some() {
            self.want_running = false; // failed - show the error, don't loop
        }

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.panel(ui));
        });

        if self.engine.active() {
            self.output_window(&ctx);
            // keep going even if the panel is minimised
            ctx.send_viewport_cmd_to(ViewportId::ROOT, ViewportCommand::RequestPaintWhileHidden);
            ctx.request_repaint_after(Duration::from_millis(250));
        } else if self.current.is_some() || self.texture.is_some() {
            self.current = None;
            self.texture = None;
            self.applied_fullscreen = None;
        }
    }

    fn on_exit(&mut self) {
        self.engine.stop();
    }
}

fn section(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(4.0);
    egui::Frame::group(ui.style()).inner_margin(8.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new(title).strong().color(ACCENT));
        add(ui);
    });
}

fn slider(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    decimals: usize,
    hint: Option<&str>,
) {
    ui.horizontal(|ui| {
        ui.add_sized([110.0, 18.0], egui::Label::new(label));
        ui.add(egui::Slider::new(v, range).fixed_decimals(decimals));
    });
    if let Some(h) = hint {
        ui.label(RichText::new(h).weak().small());
    }
}

fn mode_tag(s: &Settings) -> &'static str {
    if !s.stereo {
        return "2D";
    }
    match s.anaglyph {
        1 => "RED/CYAN",
        2 => "GREEN/MAGENTA",
        3 => "AMBER/BLUE",
        _ if s.half => "HSBS",
        _ => "FSBS",
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n - 1).collect::<String>() + "…"
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// Lay the real panel out in an 800 x 600 window and report how big its
    /// contents are compared with the space available.
    fn measure(s: Settings) -> (egui::Vec2, egui::Vec2) {
        let ctx = egui::Context::default();
        let mut visuals = egui::Visuals::dark();
        visuals.selection.bg_fill = ACCENT.gamma_multiply(0.6);
        ctx.set_visuals(visuals);
        let mut app = App::with(s, true);
        let mut result = (egui::Vec2::ZERO, egui::Vec2::ZERO);
        for _ in 0..3 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0))),
                ..Default::default()
            };
            let _ = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let avail = ui.available_size();
                    let out = egui::ScrollArea::vertical().show(ui, |ui| app.panel(ui));
                    result = (out.content_size, avail);
                });
            });
        }
        result
    }

    fn check(name: &str, s: Settings) {
        let (content, avail) = measure(s);
        eprintln!("{name}: content {:.0}x{:.0}, window area {:.0}x{:.0}", content.x, content.y, avail.x, avail.y);
        assert!(content.y <= avail.y, "{name}: panel is {:.0} tall but only {:.0} fits", content.y, avail.y);
        assert!(content.x <= avail.x + 0.5, "{name}: panel is {:.0} wide but only {:.0} fits", content.x, avail.x);
    }

    #[test]
    fn panel_fits_800x600() {
        check("defaults", Settings::default());
        check("anaglyph hint", Settings { anaglyph: 1, ..Default::default() });
        check("3D off", Settings { stereo: false, fx: true, ..Default::default() });
    }
}
