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
    pub cartoon: bool,
    /// brightness steps, 2..16
    pub cartoon_bands: u32,
    /// outline thickness in pixels, 0 = no lines
    pub cartoon_outline: f32,
    /// 0..1 how much colour areas are flattened
    pub cartoon_smooth: f32,
    /// colour boost (saturation), 1 = unchanged
    pub cartoon_boost: f32,
}

/// (name, bands, outline, smoothing, colour boost)
pub const CARTOON_PRESETS: [(&str, u32, f32, f32, f32); 4] = [
    ("Cel shade", 5, 1.5, 0.7, 1.2),
    ("Comic", 4, 2.5, 0.5, 1.4),
    ("Soft anime", 8, 1.0, 0.9, 1.15),
    ("Poster", 3, 0.0, 0.6, 1.3),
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
            fps_limit: 0,
            half: false,
            swap: false,
            show_depth: false,
            anaglyph: 0,
            paused: false,
            fullscreen: false,
            hud: true,
            use_gpu: true,
            cartoon: false,
            cartoon_bands: 5,
            cartoon_outline: 1.5,
            cartoon_smooth: 0.7,
            cartoon_boost: 1.2,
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

    pub fn apply_cartoon_preset(&mut self, i: usize) {
        let (_, bands, outline, smooth, boost) = CARTOON_PRESETS[i];
        self.cartoon_bands = bands;
        self.cartoon_outline = outline;
        self.cartoon_smooth = smooth;
        self.cartoon_boost = boost;
    }

    /// Which preset the current sliders match, if any.
    pub fn cartoon_preset(&self) -> Option<usize> {
        CARTOON_PRESETS.iter().position(|(_, b, o, s, c)| {
            *b == self.cartoon_bands
                && (o - self.cartoon_outline).abs() < 1e-3
                && (s - self.cartoon_smooth).abs() < 1e-3
                && (c - self.cartoon_boost).abs() < 1e-3
        })
    }

    /// Changes to these need the pipeline restarted.
    pub fn needs_restart(&self, other: &Settings) -> bool {
        self.source != other.source || self.use_gpu != other.use_gpu
    }
}
