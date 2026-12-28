use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use egui::Key;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::model::ClassPreset;

const MAX_RECENT_PROJECTS: usize = 12;
const APP_CONFIG_DIR_NAME: &str = "label-rs";
const APP_CONFIG_FILE_NAME: &str = "config.json";

pub const BINDABLE_KEY_TABLE: &[(Key, &str, &str)] = &[
    (Key::A, "A", "A"),
    (Key::B, "B", "B"),
    (Key::C, "C", "C"),
    (Key::D, "D", "D"),
    (Key::E, "E", "E"),
    (Key::F, "F", "F"),
    (Key::G, "G", "G"),
    (Key::H, "H", "H"),
    (Key::I, "I", "I"),
    (Key::J, "J", "J"),
    (Key::K, "K", "K"),
    (Key::L, "L", "L"),
    (Key::M, "M", "M"),
    (Key::N, "N", "N"),
    (Key::O, "O", "O"),
    (Key::P, "P", "P"),
    (Key::Q, "Q", "Q"),
    (Key::R, "R", "R"),
    (Key::S, "S", "S"),
    (Key::T, "T", "T"),
    (Key::U, "U", "U"),
    (Key::V, "V", "V"),
    (Key::W, "W", "W"),
    (Key::X, "X", "X"),
    (Key::Y, "Y", "Y"),
    (Key::Z, "Z", "Z"),
    (Key::Enter, "Enter", "Enter"),
    (Key::Tab, "Tab", "Tab"),
    (Key::Delete, "Delete", "Del"),
    (Key::Backspace, "Backspace", "Bksp"),
    (Key::Slash, "Slash", "/"),
    (Key::Backtick, "Backtick", "`"),
    (Key::Minus, "Minus", "-"),
    (Key::Equals, "Equals", "="),
    (Key::OpenBracket, "OpenBracket", "["),
    (Key::CloseBracket, "CloseBracket", "]"),
    (Key::Semicolon, "Semicolon", ";"),
    (Key::Comma, "Comma", ","),
    (Key::Period, "Period", "."),
    (Key::F1, "F1", "F1"),
    (Key::F2, "F2", "F2"),
    (Key::F3, "F3", "F3"),
    (Key::F4, "F4", "F4"),
    (Key::F5, "F5", "F5"),
    (Key::F6, "F6", "F6"),
    (Key::F7, "F7", "F7"),
    (Key::F8, "F8", "F8"),
    (Key::F9, "F9", "F9"),
    (Key::F10, "F10", "F10"),
    (Key::F11, "F11", "F11"),
    (Key::F12, "F12", "F12"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindableKey(pub Key);

impl BindableKey {
    pub fn code(self) -> &'static str {
        BINDABLE_KEY_TABLE
            .iter()
            .find(|(k, _, _)| *k == self.0)
            .map(|(_, code, _)| *code)
            .unwrap_or("Unknown")
    }

    pub fn label(self) -> &'static str {
        BINDABLE_KEY_TABLE
            .iter()
            .find(|(k, _, _)| *k == self.0)
            .map(|(_, _, lbl)| *lbl)
            .unwrap_or("?")
    }

    pub fn from_code(code: &str) -> Option<Self> {
        BINDABLE_KEY_TABLE
            .iter()
            .find(|(_, c, lbl)| c.eq_ignore_ascii_case(code) || lbl.eq_ignore_ascii_case(code))
            .map(|(k, _, _)| Self(*k))
    }

    pub fn from_egui_key(key: Key) -> Option<Self> {
        BINDABLE_KEY_TABLE
            .iter()
            .find(|(k, _, _)| *k == key)
            .map(|(k, _, _)| Self(*k))
    }
}

impl Serialize for BindableKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.code())
    }
}

impl<'de> Deserialize<'de> for BindableKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(Self::from_code(&s).unwrap_or(Self(Key::F12)))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HotkeyBindings {

    pub draw_tool: BindableKey,
    pub select_tool: BindableKey,
    pub pan_tool: BindableKey,
    pub auto_label_frame: BindableKey,
    pub confirm_box: BindableKey,
    pub delete_box: BindableKey,
    pub prev_frame: BindableKey,
    pub next_frame: BindableKey,
    pub review_and_next: BindableKey,
    pub copy_prev_frame: BindableKey,
    pub peek_raw_hold: BindableKey,
    pub fit_view: BindableKey,
    pub search_class: BindableKey,
    pub toggle_labels: BindableKey,
    pub toggle_spotlight: BindableKey,
    pub toggle_theme: BindableKey,

    pub ctrl_save: BindableKey,
    pub ctrl_undo: BindableKey,
    pub ctrl_redo: BindableKey,
    pub ctrl_copy: BindableKey,
    pub ctrl_paste: BindableKey,
}

impl Default for HotkeyBindings {
    fn default() -> Self {
        Self {
            draw_tool: BindableKey(Key::W),
            select_tool: BindableKey(Key::V),
            pan_tool: BindableKey(Key::P),
            auto_label_frame: BindableKey(Key::Q),
            confirm_box: BindableKey(Key::Enter),
            delete_box: BindableKey(Key::Delete),
            prev_frame: BindableKey(Key::A),
            next_frame: BindableKey(Key::D),
            review_and_next: BindableKey(Key::R),
            copy_prev_frame: BindableKey(Key::B),
            peek_raw_hold: BindableKey(Key::Tab),
            fit_view: BindableKey(Key::F),
            search_class: BindableKey(Key::Slash),
            toggle_labels: BindableKey(Key::L),
            toggle_spotlight: BindableKey(Key::H),
            toggle_theme: BindableKey(Key::T),
            ctrl_save: BindableKey(Key::S),
            ctrl_undo: BindableKey(Key::Z),
            ctrl_redo: BindableKey(Key::Y),
            ctrl_copy: BindableKey(Key::C),
            ctrl_paste: BindableKey(Key::V),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct YoloSettings {
    pub model_path: Option<PathBuf>,
    pub person_conf: f32,
    pub ball_conf: f32,
    pub iou_threshold: f32,

    pub person_and_ball_only: bool,

    pub replace_existing: bool,
}

impl Default for YoloSettings {
    fn default() -> Self {
        Self {
            model_path: None,
            person_conf: 0.35,
            ball_conf: 0.18,
            iou_threshold: 0.45,
            person_and_ball_only: true,
            replace_existing: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentProject {
    pub path: PathBuf,
    pub name: String,
    pub frame_count: usize,
    pub last_opened_hms: String,
}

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
    pub hotkeys: HotkeyBindings,
    #[serde(default)]
    pub yolo: YoloSettings,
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
            hotkeys: HotkeyBindings::default(),
            yolo: YoloSettings::default(),
            recent_projects: Vec::new(),
            custom_presets: Vec::new(),
        }
    }
}

impl AppConfig {
    pub fn config_file_path() -> PathBuf {
        let base_dir = resolve_os_config_base_dir().unwrap_or_else(|| PathBuf::from("."));
        base_dir.join(APP_CONFIG_DIR_NAME).join(APP_CONFIG_FILE_NAME)
    }

    pub fn load() -> Self {
        let path = Self::config_file_path();
        let Ok(content) = fs::read_to_string(&path) else {
            return Self::default();
        };
        let mut cfg: Self = serde_json::from_str(&content).unwrap_or_default();
        cfg.recent_projects.retain(|rp| rp.path.exists());
        cfg
    }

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

    pub fn record_recent_project(&mut self, dir: &Path, frame_count: usize, timestamp_str: String) {
        let canonical_or_orig = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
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
