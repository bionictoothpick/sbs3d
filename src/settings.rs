//! User settings. Saved to `settings.json` next to the exe only when the user
//! clicks "Save settings".

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// `monitor:N` | `window:<title>` | `camera:N` | `file:<path>`
    pub source: String,
    pub depth_size: u32,
    pub strength: f32,
    pub convergence: f32,
    pub temporal: f32,
    pub edge_fix: bool,
    /// 0 = unlimited
    pub fps_limit: u32,
    pub half: bool,
    pub swap: bool,
    pub show_depth: bool,
    /// 0 = side-by-side, 1 = red/cyan, 2 = green/magenta, 3 = amber/blue
    pub anaglyph: u8,
    pub paused: bool,
    pub fullscreen: bool,
    pub hud: bool,
    pub use_gpu: bool,
    /// 3D on. Off = effects only, and the depth model isn't loaded or run.
    pub stereo: bool,
    pub fx: bool,
    /// painted brush-stroke size in pixels, 0 = off
    pub fx_brush: f32,
    /// brightness steps, 0 = off
    pub fx_bands: u32,
    /// ink line strength, 0 = no lines
    pub fx_lines: f32,
    /// saturation: 0 = black and white, 1 = unchanged
    pub fx_colour: f32,
    /// 1 = full colour fill, 0 = lines only on white
    pub fx_fill: f32,
    pub fx_halftone: f32,
    pub fx_paper: f32,
    /// add outlines where the depth map has object edges (needs the depth model)
    pub fx_depth_lines: bool,
    /// run the effects at half resolution (much faster for big brushes)
    pub fx_half_res: bool,
}

pub struct FxPreset {
    pub name: &'static str,
    pub brush: f32,
    pub bands: u32,
    pub lines: f32,
    pub colour: f32,
    pub fill: f32,
    pub halftone: f32,
    pub paper: f32,
}

pub const FX_PRESETS: [FxPreset; 6] = [
    FxPreset { name: "Painted", brush: 6.0, bands: 0, lines: 0.0, colour: 1.15, fill: 1.0, halftone: 0.0, paper: 0.35 },
    FxPreset { name: "Ink & paint", brush: 5.0, bands: 0, lines: 1.0, colour: 1.2, fill: 1.0, halftone: 0.0, paper: 0.2 },
    FxPreset { name: "Cel shade", brush: 4.0, bands: 5, lines: 1.0, colour: 1.2, fill: 1.0, halftone: 0.0, paper: 0.0 },
    FxPreset { name: "Comic", brush: 4.0, bands: 4, lines: 1.5, colour: 1.4, fill: 1.0, halftone: 0.6, paper: 0.0 },
    FxPreset { name: "Sketch", brush: 2.0, bands: 0, lines: 1.3, colour: 0.0, fill: 0.15, halftone: 0.0, paper: 0.6 },
    FxPreset { name: "Poster", brush: 3.0, bands: 3, lines: 0.0, colour: 1.3, fill: 1.0, halftone: 0.0, paper: 0.0 },
];

impl Default for Settings {
    fn default() -> Self {
        Self {
            source: "monitor:1".into(),
            depth_size: 518,
            strength: 0.035,
            convergence: 0.35,
            temporal: 0.3,
            edge_fix: true,
            fps_limit: 30,
            half: false,
            swap: false,
            show_depth: false,
            anaglyph: 0,
            paused: false,
            fullscreen: false,
            hud: true,
            use_gpu: true,
            stereo: true,
            fx: false,
            fx_brush: 5.0,
            fx_bands: 0,
            fx_lines: 1.0,
            fx_colour: 1.2,
            fx_fill: 1.0,
            fx_halftone: 0.0,
            fx_paper: 0.2,
            fx_depth_lines: false,
            fx_half_res: false,
        }
    }
}

pub fn app_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn settings_path() -> PathBuf {
    app_dir().join("settings.json")
}

impl Settings {
    pub fn load() -> Self {
        let mut s: Settings = std::fs::read_to_string(settings_path())
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        s.paused = false;
        s.show_depth = false;
        s
    }

    pub fn save(&self) -> anyhow::Result<()> {
        std::fs::write(settings_path(), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn apply_fx_preset(&mut self, i: usize) {
        let p = &FX_PRESETS[i];
        self.fx_brush = p.brush;
        self.fx_bands = p.bands;
        self.fx_lines = p.lines;
        self.fx_colour = p.colour;
        self.fx_fill = p.fill;
        self.fx_halftone = p.halftone;
        self.fx_paper = p.paper;
    }

    /// Which preset the sliders still match (None once any slider moves).
    pub fn matching_fx_preset(&self) -> Option<usize> {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
        FX_PRESETS.iter().position(|p| {
            close(p.brush, self.fx_brush)
                && p.bands == self.fx_bands
                && close(p.lines, self.fx_lines)
                && close(p.colour, self.fx_colour)
                && close(p.fill, self.fx_fill)
                && close(p.halftone, self.fx_halftone)
                && close(p.paper, self.fx_paper)
        })
    }

    /// Effects that need the depth map.
    pub fn needs_depth(&self) -> bool {
        self.stereo || (self.fx && self.fx_depth_lines)
    }

    /// Changes to these need the pipeline restarted.
    pub fn needs_restart(&self, other: &Settings) -> bool {
        self.source != other.source || self.use_gpu != other.use_gpu
    }
}
