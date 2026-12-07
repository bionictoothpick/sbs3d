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
    pub preview: bool,
    pub fullscreen: bool,
    pub hud: bool,
    pub use_gpu: bool,
}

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
            preview: true,
            fullscreen: false,
            hud: true,
            use_gpu: true,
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

    /// Changes to these need the pipeline restarted.
    pub fn needs_restart(&self, other: &Settings) -> bool {
        self.source != other.source || self.use_gpu != other.use_gpu
    }
}
