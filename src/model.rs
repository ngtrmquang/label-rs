use std::collections::BTreeMap;
use std::path::PathBuf;

use egui::{Color32, CursorIcon, Pos2, Rect};
use serde::{Deserialize, Serialize};

/// Maximum undo/redo snapshots retained per image.
const MAX_HISTORY_STEPS: usize = 64;

/// Minimum normalized bounding-box span so exported `{:.6}` values never round to `0.000000`.
pub const MIN_NORM_SPAN: f32 = 1e-5;

fn default_true() -> bool {
    true
}

/// Dynamic user-configurable object class definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassDef {
    pub id: u32,
    pub name: String,
    pub color: [u8; 3],
    #[serde(default = "default_true")]
    pub visible: bool,
}

impl ClassDef {
    pub fn new(id: u32, name: impl Into<String>, color: [u8; 3]) -> Self {
        Self {
            id,
            name: name.into(),
            color,
            visible: true,
        }
    }

    #[inline]
    pub fn color32(&self) -> Color32 {
        Color32::from_rgb(self.color[0], self.color[1], self.color[2])
    }

    /// Automatically chooses dark vs white label text based on perceptual luminance.
    #[inline]
    pub fn pill_text_color(&self) -> Color32 {
        let lum = 0.299 * (self.color[0] as f32)
            + 0.587 * (self.color[1] as f32)
            + 0.114 * (self.color[2] as f32);
        if lum > 162.0 {
            Color32::from_rgb(17, 24, 39)
        } else {
            Color32::WHITE
        }
    }

    #[inline]
    pub fn fill_color(&self, selected: bool, hovered: bool) -> Color32 {
        let alpha = if selected {
            38
        } else if hovered {
            26
        } else {
            11
        };
        Color32::from_rgba_unmultiplied(self.color[0], self.color[1], self.color[2], alpha)
    }
}

/// Named reusable preset of classes (built-in or user-saved).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassPreset {
    pub name: String,
    #[serde(default)]
    pub builtin: bool,
    pub classes: Vec<ClassDef>,
}

/// Normalized YOLO bounding box (`[0.0, 1.0]` center + size) referencing a dynamic `class_id`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub class_id: u32,
    pub x_center: f32,
    pub y_center: f32,
    pub width: f32,
    pub height: f32,
}

impl BBox {
    pub fn from_corners_norm(
        class_id: u32,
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
            class_id,
            x_center: ((xmin + xmax) * 0.5).clamp(0.0, 1.0),
            y_center: ((ymin + ymax) * 0.5).clamp(0.0, 1.0),
            width: width.clamp(MIN_NORM_SPAN, 1.0),
            height: height.clamp(MIN_NORM_SPAN, 1.0),
        })
    }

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
            self.class_id,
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

    pub fn to_screen_rect(&self, image_rect: Rect) -> Rect {
        let (xmin, ymin, xmax, ymax) = self.corners_norm();
        let w = image_rect.width();
        let h = image_rect.height();
        Rect::from_min_max(
            Pos2::new(image_rect.min.x + xmin * w, image_rect.min.y + ymin * h),
            Pos2::new(image_rect.min.x + xmax * w, image_rect.min.y + ymax * h),
        )
    }

    pub fn translated_clamped(&self, dx_norm: f32, dy_norm: f32) -> Self {
        let half_w = (self.width * 0.5).min(0.5);
        let half_h = (self.height * 0.5).min(0.5);
        let new_cx = (self.x_center + dx_norm).clamp(half_w, 1.0 - half_w);
        let new_cy = (self.y_center + dy_norm).clamp(half_h, 1.0 - half_h);
        Self {
            class_id: self.class_id,
            x_center: new_cx,
            y_center: new_cy,
            width: self.width.clamp(MIN_NORM_SPAN, 1.0),
            height: self.height.clamp(MIN_NORM_SPAN, 1.0),
        }
    }

    pub fn pixel_size(&self, dims: (u32, u32)) -> (u32, u32) {
        let pw = (self.width * dims.0 as f32).round().max(1.0) as u32;
        let ph = (self.height * dims.1 as f32).round().max(1.0) as u32;
        (pw, ph)
    }
}

/// Clipboard buffer for `Ctrl+C` / `Ctrl+V` bounding-box copying across or within frames.
#[derive(Debug, Clone, Default)]
pub struct BoxClipboard {
    pub boxes: Vec<BBox>,
    pub source_frame_idx: Option<usize>,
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
            Self::North => y0 = ny,
            Self::NorthEast => {
                x1 = nx;
                y0 = ny;
            }
            Self::East => x1 = nx,
            Self::SouthEast => {
                x1 = nx;
                y1 = ny;
            }
            Self::South => y1 = ny,
            Self::SouthWest => {
                x0 = nx;
                y1 = ny;
            }
            Self::West => x0 = nx,
        }
        (x0, y0, x1, y1)
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnnotationTab {
    #[default]
    Classes,
    Layers,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SidebarFilter {
    #[default]
    All,
    Unreviewed,
    Reviewed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExportFilter {
    #[default]
    AllImages,
    ReviewedOnly,
}

/// Per-image state with full Undo (`Ctrl+Z`) and Redo (`Ctrl+Y` / `Ctrl+Shift+Z`) stacks.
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
    pub redo_stack: Vec<Vec<BBox>>,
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
            redo_stack: Vec::new(),
        }
    }

    /// Captures `self.boxes` before an edit and clears `redo_stack`.
    pub fn push_undo_snapshot(&mut self) {
        let snapshot = self.boxes.clone();
        self.push_custom_undo_snapshot(snapshot);
    }

    /// Pushes an explicit pre-drag snapshot onto `undo_stack` and clears `redo_stack`.
    pub fn push_custom_undo_snapshot(&mut self, snapshot: Vec<BBox>) {
        self.redo_stack.clear();
        if self.undo_stack.last() == Some(&snapshot) {
            return;
        }
        if self.undo_stack.len() >= MAX_HISTORY_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snapshot);
    }

    /// Undoes the last edit, pushing current state onto `redo_stack`.
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        if self.redo_stack.len() >= MAX_HISTORY_STEPS {
            self.redo_stack.remove(0);
        }
        let current = std::mem::replace(&mut self.boxes, prev);
        self.redo_stack.push(current);
        true
    }

    /// Redoes the most recently undone edit (`Ctrl+Y` / `Ctrl+Shift+Z`).
    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        if self.undo_stack.len() >= MAX_HISTORY_STEPS {
            self.undo_stack.remove(0);
        }
        let current = std::mem::replace(&mut self.boxes, next);
        self.undo_stack.push(current);
        true
    }
}

/// Dynamic Class Schema mutations that keep all `ImageEntry` bounding boxes synchronized.
pub fn change_or_swap_class_id(
    classes: &mut Vec<ClassDef>,
    entries: &mut [ImageEntry],
    old_id: u32,
    new_id: u32,
) -> bool {
    if old_id == new_id {
        return false;
    }
    let Some(src_pos) = classes.iter().position(|c| c.id == old_id) else {
        return false;
    };

    if let Some(dst_pos) = classes.iter().position(|c| c.id == new_id) {
        // Swap IDs between the two classes and swap box IDs across all frames
        classes[src_pos].id = new_id;
        classes[dst_pos].id = old_id;

        for entry in entries.iter_mut() {
            if entry
                .boxes
                .iter()
                .any(|b| b.class_id == old_id || b.class_id == new_id)
            {
                entry.push_undo_snapshot();
                for b in &mut entry.boxes {
                    if b.class_id == old_id {
                        b.class_id = new_id;
                    } else if b.class_id == new_id {
                        b.class_id = old_id;
                    }
                }
            }
        }
    } else {
        classes[src_pos].id = new_id;
        for entry in entries.iter_mut() {
            if entry.boxes.iter().any(|b| b.class_id == old_id) {
                entry.push_undo_snapshot();
                for b in &mut entry.boxes {
                    if b.class_id == old_id {
                        b.class_id = new_id;
                    }
                }
            }
        }
    }

    classes.sort_by_key(|c| c.id);
    true
}

/// Compacts class IDs sequentially into `0..N-1` while remapping all bounding boxes across `entries`.
pub fn compact_class_ids_sequential(classes: &mut Vec<ClassDef>, entries: &mut [ImageEntry]) -> bool {
    classes.sort_by_key(|c| c.id);
    let mut remap = BTreeMap::new();
    let mut any_changed = false;

    for (new_idx, cls) in classes.iter_mut().enumerate() {
        let target_id = new_idx as u32;
        if cls.id != target_id {
            any_changed = true;
        }
        remap.insert(cls.id, target_id);
        cls.id = target_id;
    }

    if !any_changed {
        return false;
    }

    for entry in entries.iter_mut() {
        if !entry.boxes.is_empty() {
            entry.push_undo_snapshot();
            for b in &mut entry.boxes {
                if let Some(&mapped) = remap.get(&b.class_id) {
                    b.class_id = mapped;
                }
            }
        }
    }
    true
}

/// Serializable per-image record persisted to `.label_rs_workspace.json` inside each dataset folder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedImageRecord {
    pub status: ReviewStatus,
    pub boxes: Vec<BBox>,
}

/// Dataset-local workspace file (`.label_rs_workspace.json`) storing project classes & box progress.
/// Note: global settings (`dark_mode`, `touchpad_pan`, `recent_projects`) live in OS `AppConfig`!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceProgressFile {
    pub version: u32,
    pub dataset_root: String,
    pub last_selected_key: Option<String>,
    #[serde(default)]
    pub classes: Vec<ClassDef>,
    pub images: BTreeMap<String, SavedImageRecord>,
}

impl Default for WorkspaceProgressFile {
    fn default() -> Self {
        Self {
            version: 1,
            dataset_root: String::new(),
            last_selected_key: None,
            classes: Vec::new(),
            images: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_and_redo_roundtrip_and_clear_on_new_edit() {
        let mut entry = ImageEntry::new(
            PathBuf::from("f1.jpg"),
            "f1.jpg".into(),
            "f1.jpg".into(),
            None,
            vec![],
        );

        let b1 = BBox::from_corners_norm(0, 0.1, 0.1, 0.2, 0.2).unwrap();
        entry.push_undo_snapshot();
        entry.boxes.push(b1);
        assert_eq!(entry.boxes.len(), 1);

        assert!(entry.undo());
        assert_eq!(entry.boxes.len(), 0);
        assert_eq!(entry.redo_stack.len(), 1);

        assert!(entry.redo());
        assert_eq!(entry.boxes.len(), 1);

        // Undo again, then make a brand-new edit -> redo_stack must clear
        assert!(entry.undo());
        let b2 = BBox::from_corners_norm(2, 0.4, 0.4, 0.6, 0.6).unwrap();
        entry.push_undo_snapshot();
        entry.boxes.push(b2);
        assert!(entry.redo_stack.is_empty());
        assert!(!entry.redo());
    }

    #[test]
    fn swapping_class_ids_updates_boxes_across_frames() {
        let mut classes = vec![
            ClassDef::new(0, "ball", [255, 255, 0]),
            ClassDef::new(1, "player", [0, 120, 255]),
        ];
        let mut entries = vec![ImageEntry::new(
            PathBuf::from("a.jpg"),
            "a.jpg".into(),
            "a.jpg".into(),
            None,
            vec![
                BBox::from_corners_norm(0, 0.1, 0.1, 0.2, 0.2).unwrap(),
                BBox::from_corners_norm(1, 0.5, 0.5, 0.7, 0.8).unwrap(),
            ],
        )];

        assert!(change_or_swap_class_id(&mut classes, &mut entries, 0, 1));
        assert_eq!(classes[0].id, 0);
        assert_eq!(classes[0].name, "player");
        assert_eq!(classes[1].id, 1);
        assert_eq!(classes[1].name, "ball");

        // Box 0 (was ball=0) is now ball=1; Box 1 (was player=1) is now player=0
        assert_eq!(entries[0].boxes[0].class_id, 1);
        assert_eq!(entries[0].boxes[1].class_id, 0);
    }
}
