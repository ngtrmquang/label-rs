use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::model::ClassPreset;

const MAX_RECENT_PROJECTS: usize = 12;
const APP_CONFIG_DIR_NAME: &str = "label-rs";
const APP_CONFIG_FILE_NAME: &str = "config.json";

/// Metadata for a recently opened dataset folder persisted in OS config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentProject {
    pub path: PathBuf,
    pub name: String,
    pub frame_count: usize,
    pub last_opened_hms: String,
}

/// Global user preferences stored in the OS configuration directory
/// (`%APPDATA%\label-rs\config.json` on Windows, `~/.config/label-rs/config.json` on Linux,
/// `~/Library/Application Support/label-rs/config.json` on macOS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub dark_mode: bool,
    #[serde(default = "default_true")]
    pub touchpad_pan: bool,
    #[serde(default)]
    pub show_all_labels: bool,
    #[serde(default = "default_true")]
    pub focus_dim: bool,
    #[serde(default)]
    pub recent_projects: Vec<RecentProject>,
    #[serde(default)]
    pub custom_presets: Vec<ClassPreset>,
}

fn default_true() -> bool {
    true
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            dark_mode: false,
            touchpad_pan: true,
            show_all_labels: false,
            focus_dim: true,
            recent_projects: Vec::new(),
            custom_presets: Vec::new(),
        }
    }
}

impl AppConfig {
    /// Resolves the platform-native application configuration file path.
    pub fn config_file_path() -> PathBuf {
        let base_dir = resolve_os_config_base_dir().unwrap_or_else(|| PathBuf::from("."));
        base_dir.join(APP_CONFIG_DIR_NAME).join(APP_CONFIG_FILE_NAME)
    }

    /// Loads global configuration from the OS config folder (falling back to defaults on first run).
    pub fn load() -> Self {
        let path = Self::config_file_path();
        let Ok(content) = fs::read_to_string(&path) else {
            return Self::default();
        };
        let mut cfg: Self = serde_json::from_str(&content).unwrap_or_default();
        // Prune recent project directories that no longer exist on disk
        cfg.recent_projects.retain(|rp| rp.path.exists());
        cfg
    }

    /// Atomically persists global settings to the OS config folder.
    pub fn save(&self) -> Result<PathBuf, String> {
        let path = Self::config_file_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating config dir {}: {e}", parent.display()))?;
        }

        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed serializing AppConfig: {e}"))?;

        let tmp_path = path.with_extension("json.tmp");
        fs::write(&tmp_path, json)
            .map_err(|e| format!("Failed writing {}: {e}", tmp_path.display()))?;

        if fs::rename(&tmp_path, &path).is_err() {
            let _ = fs::remove_file(&path);
            fs::rename(&tmp_path, &path)
                .map_err(|e| format!("Failed finalizing {}: {e}", path.display()))?;
        }
        Ok(path)
    }

    /// Inserts or bumps a dataset directory to the top of `recent_projects` and saves OS config.
    pub fn record_recent_project(&mut self, dir: &Path, frame_count: usize, timestamp_str: String) {
        let canonical_or_orig = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        // Strip Windows UNC `\\?\` prefix if added by `canonicalize` so paths look clean in UI
        let clean_path = strip_windows_verbatim_prefix(&canonical_or_orig);
        let name = clean_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| clean_path.display().to_string());

        self.recent_projects
            .retain(|p| !paths_equivalent(&p.path, &clean_path));
        self.recent_projects.insert(
            0,
            RecentProject {
                path: clean_path,
                name,
                frame_count,
                last_opened_hms: timestamp_str,
            },
        );
        if self.recent_projects.len() > MAX_RECENT_PROJECTS {
            self.recent_projects.truncate(MAX_RECENT_PROJECTS);
        }
        let _ = self.save();
    }

    pub fn remove_recent_project(&mut self, target: &Path) {
        self.recent_projects
            .retain(|p| !paths_equivalent(&p.path, target));
        let _ = self.save();
    }
}

fn resolve_os_config_base_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = env::var_os("APPDATA") {
            return Some(PathBuf::from(appdata));
        }
        if let Some(userprofile) = env::var_os("USERPROFILE") {
            return Some(PathBuf::from(userprofile).join("AppData").join("Roaming"));
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env::var_os("HOME") {
            return Some(
                PathBuf::from(home)
                    .join("Library")
                    .join("Application Support"),
            );
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = env::var_os("XDG_CONFIG_HOME") {
            return Some(PathBuf::from(xdg));
        }
        if let Some(home) = env::var_os("HOME") {
            return Some(PathBuf::from(home).join(".config"));
        }
    }

    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        path.to_path_buf()
    }
}

fn paths_equivalent(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    a.to_string_lossy()
        .eq_ignore_ascii_case(&b.to_string_lossy())
}
