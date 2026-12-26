use std::collections::BTreeMap;
use std::path::PathBuf;

use egui::{Color32, CursorIcon, Pos2, Rect};
use serde::{Deserialize, Serialize};

/// Maximum undo snapshots retained per image.
const MAX_UNDO_HISTORY: usize = 64;

/// Minimum normalized bounding-box span so exported `{:.6}` values never round to `0.000000`.
pub const MIN_NORM_SPAN: f32 = 1e-5;

/// Fixed 3-class Futsal object schema (Roboflow alphabetical order):
/// - `0: ball`       (Chartreuse / Lime-Yellow)
/// - `1: goalkeeper` (Crimson / Hot Red-Pink)
/// - `2: player`     (Magenta / Fuchsia)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum FutsalClass {
    Ball = 0,
    Goalkeeper = 1,
    Player = 2,
}

impl FutsalClass {
    pub const ALL: [Self; 3] = [Self::Ball, Self::Goalkeeper, Self::Player];
    pub const CANONICAL_NAMES: [&'static str; 3] = ["ball", "goalkeeper", "player"];

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Ball),
            1 => Some(Self::Goalkeeper),
            2 => Some(Self::Player),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ball" | "football" | "futsal-ball" | "soccer-ball" | "sports ball" => Some(Self::Ball),
            "goalkeeper" | "gk" | "goalie" | "keeper" => Some(Self::Goalkeeper),
            "player" | "players" => Some(Self::Player),
            _ => None,
        }
    }

    #[inline]
    pub fn id(self) -> u8 {
        self as u8
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Self::Ball => "ball",
            Self::Goalkeeper => "goalkeeper",
            Self::Player => "player",
        }
    }

    #[inline]
    pub fn shortcut_digit(self) -> &'static str {
        match self {
            Self::Ball => "1",
            Self::Goalkeeper => "2",
            Self::Player => "3",
        }
    }

    /// Roboflow-matched vivid high-contrast colors:
    /// - `0: ball`       -> Lime-Yellow (`#CCFF00`)
    /// - `1: goalkeeper` -> Crimson Pink-Red (`#E6005C`)
    /// - `2: player`     -> Vivid Magenta (`#D900FF`)
    #[inline]
    pub fn color(self) -> Color32 {
        match self {
            Self::Ball => Color32::from_rgb(204, 255, 0),
            Self::Goalkeeper => Color32::from_rgb(230, 0, 92),
            Self::Player => Color32::from_rgb(217, 0, 255),
        }
    }

    /// High-contrast text color for filled label badges.
    #[inline]
    pub fn pill_text_color(self) -> Color32 {
        match self {
            Self::Ball => Color32::from_rgb(18, 22, 10),
            Self::Goalkeeper | Self::Player => Color32::WHITE,
        }
    }

    /// Subtle interior tint so futsal players & fast-moving balls remain crisp inside boxes.
    #[inline]
    pub fn fill_color(self, selected: bool, hovered: bool) -> Color32 {
        let base = self.color();
        let alpha = if selected {
            34
        } else if hovered {
            24
        } else {
            10
        };
        Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha)
    }
}

/// Normalized YOLO bounding box (`[0.0, 1.0]` center + size).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub class: FutsalClass,
    pub x_center: f32,
    pub y_center: f32,
    pub width: f32,
    pub height: f32,
}

impl BBox {
    /// Construct a validated, clamped bounding box from normalized corner coordinates.
    pub fn from_corners_norm(
        class: FutsalClass,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    ) -> Option<Self> {
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
            return None;
        }
        let xmin = x0.min(x1).clamp(0.0, 1.0);
        let xmax = x0.max(x1).clamp(0.0, 1.0);
        let ymin = y0.min(y1).clamp(0.0, 1.0);
        let ymax = y0.max(y1).clamp(0.0, 1.0);

        let width = xmax - xmin;
        let height = ymax - ymin;
        if width < MIN_NORM_SPAN || height < MIN_NORM_SPAN {
            return None;
        }

        Some(Self {
            class,
            x_center: ((xmin + xmax) * 0.5).clamp(0.0, 1.0),
            y_center: ((ymin + ymax) * 0.5).clamp(0.0, 1.0),
            width: width.clamp(MIN_NORM_SPAN, 1.0),
            height: height.clamp(MIN_NORM_SPAN, 1.0),
        })
    }

    /// Strictly clamps box corners into `[0.0, 1.0]` and rejects degenerate or non-finite boxes.
    pub fn sanitized(&self) -> Option<Self> {
        if !(self.x_center.is_finite()
            && self.y_center.is_finite()
            && self.width.is_finite()
            && self.height.is_finite())
        {
            return None;
        }
        if self.width <= 0.0 || self.height <= 0.0 {
            return None;
        }
        let half_w = self.width * 0.5;
        let half_h = self.height * 0.5;
        Self::from_corners_norm(
            self.class,
            self.x_center - half_w,
            self.y_center - half_h,
            self.x_center + half_w,
            self.y_center + half_h,
        )
    }

    #[inline]
    pub fn corners_norm(&self) -> (f32, f32, f32, f32) {
        let half_w = self.width * 0.5;
        let half_h = self.height * 0.5;
        (
            (self.x_center - half_w).clamp(0.0, 1.0),
            (self.y_center - half_h).clamp(0.0, 1.0),
            (self.x_center + half_w).clamp(0.0, 1.0),
            (self.y_center + half_h).clamp(0.0, 1.0),
        )
    }

    #[inline]
    pub fn area_norm(&self) -> f32 {
        self.width * self.height
    }

    /// Projects normalized `[0.0, 1.0]` coordinates onto the rendered image rectangle on screen.
    pub fn to_screen_rect(&self, image_rect: Rect) -> Rect {
        let (xmin, ymin, xmax, ymax) = self.corners_norm();
        let w = image_rect.width();
        let h = image_rect.height();
        Rect::from_min_max(
            Pos2::new(image_rect.min.x + xmin * w, image_rect.min.y + ymin * h),
            Pos2::new(image_rect.min.x + xmax * w, image_rect.min.y + ymax * h),
        )
    }

    /// Translates the bounding box by `(dx_norm, dy_norm)` without distorting its width/height
    /// at the image boundary.
    pub fn translated_clamped(&self, dx_norm: f32, dy_norm: f32) -> Self {
        let half_w = (self.width * 0.5).min(0.5);
        let half_h = (self.height * 0.5).min(0.5);
        let new_cx = (self.x_center + dx_norm).clamp(half_w, 1.0 - half_w);
        let new_cy = (self.y_center + dy_norm).clamp(half_h, 1.0 - half_h);
        Self {
            class: self.class,
            x_center: new_cx,
            y_center: new_cy,
            width: self.width.clamp(MIN_NORM_SPAN, 1.0),
            height: self.height.clamp(MIN_NORM_SPAN, 1.0),
        }
    }

    /// Approximate dimensions in source image pixels for UI display.
    pub fn pixel_size(&self, dims: (u32, u32)) -> (u32, u32) {
        let pw = (self.width * dims.0 as f32).round().max(1.0) as u32;
        let ph = (self.height * dims.1 as f32).round().max(1.0) as u32;
        (pw, ph)
    }
}

/// 8-way resize handles on a selected bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeHandle {
    NorthWest,
    North,
    NorthEast,
    East,
    SouthEast,
    South,
    SouthWest,
    West,
}

impl ResizeHandle {
    pub const ALL: [Self; 8] = [
        Self::NorthWest,
        Self::North,
        Self::NorthEast,
        Self::East,
        Self::SouthEast,
        Self::South,
        Self::SouthWest,
        Self::West,
    ];

    pub fn position(self, rect: Rect) -> Pos2 {
        let c = rect.center();
        match self {
            Self::NorthWest => rect.left_top(),
            Self::North => Pos2::new(c.x, rect.top()),
            Self::NorthEast => rect.right_top(),
            Self::East => Pos2::new(rect.right(), c.y),
            Self::SouthEast => rect.right_bottom(),
            Self::South => Pos2::new(c.x, rect.bottom()),
            Self::SouthWest => rect.left_bottom(),
            Self::West => Pos2::new(rect.left(), c.y),
        }
    }

    pub fn cursor_icon(self) -> CursorIcon {
        match self {
            Self::NorthWest | Self::SouthEast => CursorIcon::ResizeNwSe,
            Self::NorthEast | Self::SouthWest => CursorIcon::ResizeNeSw,
            Self::North | Self::South => CursorIcon::ResizeVertical,
            Self::East | Self::West => CursorIcon::ResizeHorizontal,
        }
    }

    /// Computes updated normalized corners `(x0, y0, x1, y1)` when dragging `self` to `(nx, ny)`.
    pub fn apply_to_corners(
        self,
        orig: (f32, f32, f32, f32),
        nx: f32,
        ny: f32,
    ) -> (f32, f32, f32, f32) {
        let (mut x0, mut y0, mut x1, mut y1) = orig;
        let nx = nx.clamp(0.0, 1.0);
        let ny = ny.clamp(0.0, 1.0);
        match self {
            Self::NorthWest => {
                x0 = nx;
                y0 = ny;
            }
            Self::North => {
                y0 = ny;
            }
            Self::NorthEast => {
                x1 = nx;
                y0 = ny;
            }
            Self::East => {
                x1 = nx;
            }
            Self::SouthEast => {
                x1 = nx;
                y1 = ny;
            }
            Self::South => {
                y1 = ny;
            }
            Self::SouthWest => {
                x0 = nx;
                y1 = ny;
            }
            Self::West => {
                x0 = nx;
            }
        }
        (x0, y0, x1, y1)
    }
}

/// Frame review status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ReviewStatus {
    #[default]
    Unreviewed,
    Reviewed,
}

impl ReviewStatus {
    #[inline]
    pub fn is_reviewed(self) -> bool {
        matches!(self, Self::Reviewed)
    }
}

/// Roboflow-style left panel annotation tabs (`Classes` | `Layers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnnotationTab {
    #[default]
    Classes,
    Layers,
}

/// Filter modes for the frame list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SidebarFilter {
    #[default]
    All,
    Unreviewed,
    Reviewed,
}

/// Filter modes for Roboflow dataset export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExportFilter {
    #[default]
    AllImages,
    ReviewedOnly,
}

/// Per-image state managed in memory during an annotation session.
#[derive(Debug, Clone)]
pub struct ImageEntry {
    pub image_path: PathBuf,
    pub file_name: String,
    pub rel_key: String,
    pub source_label_path: Option<PathBuf>,
    pub boxes: Vec<BBox>,
    pub status: ReviewStatus,
    pub dimensions: Option<(u32, u32)>,
    pub undo_stack: Vec<Vec<BBox>>,
}

impl ImageEntry {
    pub fn new(
        image_path: PathBuf,
        file_name: String,
        rel_key: String,
        source_label_path: Option<PathBuf>,
        boxes: Vec<BBox>,
    ) -> Self {
        Self {
            image_path,
            file_name,
            rel_key,
            source_label_path,
            boxes,
            status: ReviewStatus::Unreviewed,
            dimensions: None,
            undo_stack: Vec::new(),
        }
    }

    pub fn push_undo_snapshot(&mut self) {
        let snapshot = self.boxes.clone();
        self.push_custom_undo_snapshot(snapshot);
    }

    pub fn push_custom_undo_snapshot(&mut self, snapshot: Vec<BBox>) {
        if self.undo_stack.last() == Some(&snapshot) {
            return;
        }
        if self.undo_stack.len() >= MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snapshot);
    }

    pub fn undo(&mut self) -> bool {
        if let Some(prev) = self.undo_stack.pop() {
            self.boxes = prev;
            true
        } else {
            false
        }
    }
}

/// Result of inspecting an existing `data.yaml` file.
#[derive(Debug, Clone)]
pub struct DataYamlVerification {
    pub path: PathBuf,
    pub nc: Option<usize>,
    pub names: Vec<String>,
    pub kind: DataYamlVerificationKind,
}

#[derive(Debug, Clone)]
pub enum DataYamlVerificationKind {
    /// Matches `nc: 3` and `names: ['ball', 'goalkeeper', 'player']` identically.
    ExactMatch,
    /// Contains recognized futsal classes in a different order (or includes `referee` to drop).
    Remappable {
        /// Maps `source_class_id -> Option<FutsalClass>` (`None` drops e.g. `referee`).
        remap_table: Vec<Option<FutsalClass>>,
        dropped_names: Vec<String>,
    },
    /// Unknown or incompatible class mapping.
    Mismatch { reason: String },
}

/// Serializable per-image record persisted to `.futsal_workspace.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedImageRecord {
    pub status: ReviewStatus,
    pub boxes: Vec<BBox>,
}

/// Root JSON document auto-saved locally so annotation progress is never lost on close.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceProgressFile {
    pub version: u32,
    pub dataset_root: String,
    pub last_selected_key: Option<String>,
    #[serde(default)]
    pub dark_mode: bool,
    #[serde(default = "default_true")]
    pub touchpad_pan: bool,
    pub images: BTreeMap<String, SavedImageRecord>,
}

fn default_true() -> bool {
    true
}

impl Default for WorkspaceProgressFile {
    fn default() -> Self {
        Self {
            version: 2,
            dataset_root: String::new(),
            last_selected_key: None,
            dark_mode: false,
            touchpad_pan: true,
            images: BTreeMap::new(),
        }
    }
}
