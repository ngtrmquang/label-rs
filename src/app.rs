use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use egui::{
    Align, Align2, Color32, ColorImage, Context, CursorIcon, Event, FontId, Id, Key, Layout,
    Margin, Painter, PointerButton, Pos2, Rect, RichText, Rounding, ScrollArea, Sense, Stroke,
    TextureFilter, TextureHandle, TextureOptions, TextureWrapMode, Ui, Vec2,
};

use crate::config::{AppConfig, BindableKey, HotkeyBindings, BINDABLE_KEY_TABLE};
use crate::io::export::{export_for_roboflow, ExportOptions, ExportSummary};
use crate::io::yolo::load_classes_from_data_yaml;
use crate::io::{load_dataset_from_paths, save_workspace_progress, WORKSPACE_SAVE_FILENAME};
use crate::model::{
    change_or_swap_class_id, compact_class_ids_sequential, AnnotationTab, BBox, BoxClipboard,
    ClassDef, ClassPreset, ExportFilter, ImageEntry, ResizeHandle, ReviewStatus, SidebarFilter,
};
use crate::presets::{builtin_presets, futsal_preset, palette_color};
use crate::yolo_infer::{
    bbox_iou_norm, AutoLabelEvent, AutoLabelJob, AutoLabelWorker, FrameJobItem,
};

const TEXTURE_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
const HANDLE_HIT_RADIUS: f32 = 8.0;
const MIN_DRAW_SCREEN_PX: f32 = 4.0;
const SCROLLBAR_THICKNESS: f32 = 14.0;

#[derive(Clone, Copy)]
struct ThemePalette {
    purple: Color32,
    purple_soft: Color32,
    purple_border: Color32,
    bg_panel: Color32,
    bg_canvas: Color32,
    bg_pill: Color32,
    bg_hover: Color32,
    border: Color32,
    text_primary: Color32,
    text_muted: Color32,
    green_bg: Color32,
    green_fg: Color32,
    green_solid: Color32,
    amber_bg: Color32,
    amber_fg: Color32,
    red_fg: Color32,
    red_hover_bg: Color32,
    scrollbar_track: Color32,
    scrollbar_thumb: Color32,
    scrollbar_thumb_active: Color32,
    hud_bg: Color32,
}

impl ThemePalette {
    fn light() -> Self {
        Self {
            purple: Color32::from_rgb(103, 6, 206),
            purple_soft: Color32::from_rgb(245, 238, 255),
            purple_border: Color32::from_rgb(167, 114, 240),
            bg_panel: Color32::WHITE,
            bg_canvas: Color32::from_rgb(242, 244, 247),
            bg_pill: Color32::from_rgb(241, 243, 246),
            bg_hover: Color32::from_rgb(247, 248, 251),
            border: Color32::from_rgb(226, 229, 235),
            text_primary: Color32::from_rgb(17, 24, 39),
            text_muted: Color32::from_rgb(107, 114, 128),
            green_bg: Color32::from_rgb(220, 252, 231),
            green_fg: Color32::from_rgb(21, 128, 61),
            green_solid: Color32::from_rgb(22, 163, 74),
            amber_bg: Color32::from_rgb(254, 243, 199),
            amber_fg: Color32::from_rgb(180, 83, 9),
            red_fg: Color32::from_rgb(220, 38, 38),
            red_hover_bg: Color32::from_rgb(254, 226, 226),
            scrollbar_track: Color32::from_rgba_unmultiplied(226, 230, 238, 220),
            scrollbar_thumb: Color32::from_rgb(165, 174, 190),
            scrollbar_thumb_active: Color32::from_rgb(103, 6, 206),
            hud_bg: Color32::from_rgba_unmultiplied(255, 255, 255, 238),
        }
    }

    fn dark() -> Self {
        Self {
            purple: Color32::from_rgb(147, 51, 234),
            purple_soft: Color32::from_rgb(52, 34, 84),
            purple_border: Color32::from_rgb(147, 51, 234),
            bg_panel: Color32::from_rgb(26, 29, 38),
            bg_canvas: Color32::from_rgb(17, 19, 25),
            bg_pill: Color32::from_rgb(38, 43, 56),
            bg_hover: Color32::from_rgb(34, 39, 50),
            border: Color32::from_rgb(48, 55, 70),
            text_primary: Color32::from_rgb(241, 245, 249),
            text_muted: Color32::from_rgb(148, 163, 184),
            green_bg: Color32::from_rgb(20, 74, 44),
            green_fg: Color32::from_rgb(134, 239, 172),
            green_solid: Color32::from_rgb(22, 163, 74),
            amber_bg: Color32::from_rgb(72, 52, 18),
            amber_fg: Color32::from_rgb(253, 224, 71),
            red_fg: Color32::from_rgb(248, 113, 113),
            red_hover_bg: Color32::from_rgb(95, 28, 28),
            scrollbar_track: Color32::from_rgba_unmultiplied(28, 32, 42, 225),
            scrollbar_thumb: Color32::from_rgb(82, 92, 114),
            scrollbar_thumb_active: Color32::from_rgb(168, 85, 247),
            hud_bg: Color32::from_rgba_unmultiplied(26, 29, 38, 238),
        }
    }

    fn get(dark_mode: bool) -> Self {
        if dark_mode {
            Self::dark()
        } else {
            Self::light()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTool {
    Select,
    Draw,
    Pan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HotkeySlot {
    DrawTool,
    SelectTool,
    PanTool,
    AutoLabelFrame,
    ConfirmBox,
    DeleteBox,
    PrevFrame,
    NextFrame,
    ReviewAndNext,
    CopyPrevFrame,
    PeekRawHold,
    FitView,
    SearchClass,
    ToggleLabels,
    ToggleSpotlight,
    ToggleTheme,
    CtrlSave,
    CtrlUndo,
    CtrlRedo,
    CtrlCopy,
    CtrlPaste,
}

struct DecodedImage {
    path: PathBuf,
    width: u32,
    height: u32,
    result: Result<ColorImage, String>,
}

#[derive(Default)]
struct LoaderQueue {
    pending: VecDeque<PathBuf>,
    in_flight: HashSet<PathBuf>,
    shutdown: bool,
}

struct AsyncImageLoader {
    shared: Arc<(Mutex<LoaderQueue>, Condvar)>,
    rx: Receiver<DecodedImage>,
}

impl AsyncImageLoader {
    fn new(egui_ctx: Context) -> Self {
        let shared = Arc::new((Mutex::new(LoaderQueue::default()), Condvar::new()));
        let (tx, rx) = mpsc::channel::<DecodedImage>();

        for worker_id in 0..2 {
            let shared_clone = Arc::clone(&shared);
            let tx_clone: Sender<DecodedImage> = tx.clone();
            let ctx_clone = egui_ctx.clone();

            let _ = thread::Builder::new()
                .name(format!("label-rs-decoder-{worker_id}"))
                .spawn(move || Self::worker_loop(shared_clone, tx_clone, ctx_clone));
        }

        Self { shared, rx }
    }

    fn worker_loop(
        shared: Arc<(Mutex<LoaderQueue>, Condvar)>,
        tx: Sender<DecodedImage>,
        egui_ctx: Context,
    ) {
        let (lock, cvar) = &*shared;
        loop {
            let next_path = {
                let mut q = lock.lock().unwrap();
                while q.pending.is_empty() && !q.shutdown {
                    q = cvar.wait(q).unwrap();
                }
                if q.shutdown {
                    return;
                }
                let path = q.pending.pop_front().unwrap();
                q.in_flight.insert(path.clone());
                path
            };

            let decoded = match image::open(&next_path) {
                Ok(dyn_img) => {
                    let rgba = dyn_img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    let pixels = rgba.into_raw();
                    let color_img =
                        ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &pixels);
                    DecodedImage {
                        path: next_path.clone(),
                        width: w,
                        height: h,
                        result: Ok(color_img),
                    }
                }
                Err(err) => DecodedImage {
                    path: next_path.clone(),
                    width: 0,
                    height: 0,
                    result: Err(format!("Failed decoding {}: {err}", next_path.display())),
                },
            };

            {
                let mut q = lock.lock().unwrap();
                q.in_flight.remove(&next_path);
            }

            if tx.send(decoded).is_err() {
                return;
            }
            egui_ctx.request_repaint();
        }
    }

    fn request_prioritized(&self, ordered_paths: Vec<PathBuf>, cache: &TextureCache) {
        let (lock, cvar) = &*self.shared;
        let mut q = lock.lock().unwrap();
        q.pending.clear();

        for path in ordered_paths {
            if cache.contains(&path) || q.in_flight.contains(&path) || q.pending.contains(&path) {
                continue;
            }
            q.pending.push_back(path);
        }

        if !q.pending.is_empty() {
            cvar.notify_all();
        }
    }
}

impl Drop for AsyncImageLoader {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        if let Ok(mut q) = lock.lock() {
            q.shutdown = true;
            cvar.notify_all();
        }
    }
}

struct CachedTexture {
    handle: TextureHandle,
    dimensions: (u32, u32),
    byte_size: usize,
    last_access: u64,
}

#[derive(Default)]
struct TextureCache {
    map: HashMap<PathBuf, CachedTexture>,
    failed: HashMap<PathBuf, String>,
    total_bytes: usize,
    clock: u64,
}

impl TextureCache {
    fn contains(&self, path: &Path) -> bool {
        self.map.contains_key(path) || self.failed.contains_key(path)
    }

    fn get(&mut self, path: &Path) -> Option<(&TextureHandle, (u32, u32))> {
        self.clock += 1;
        let tick = self.clock;
        let item = self.map.get_mut(path)?;
        item.last_access = tick;
        Some((&item.handle, item.dimensions))
    }

    fn get_error(&self, path: &Path) -> Option<&str> {
        self.failed.get(path).map(String::as_str)
    }

    fn insert(
        &mut self,
        ctx: &Context,
        path: PathBuf,
        width: u32,
        height: u32,
        image: ColorImage,
        protected: Option<&Path>,
    ) {
        let byte_size = image.pixels.len() * 4;
        let tex_opts = TextureOptions {
            magnification: TextureFilter::Nearest,
            minification: TextureFilter::Linear,
            wrap_mode: TextureWrapMode::ClampToEdge,
            mipmap_mode: None,
        };
        let tex_name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "frame".to_string());
        let handle = ctx.load_texture(tex_name, image, tex_opts);

        self.clock += 1;
        if let Some(old) = self.map.remove(&path) {
            self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
        }
        self.failed.remove(&path);

        self.total_bytes += byte_size;
        self.map.insert(
            path,
            CachedTexture {
                handle,
                dimensions: (width, height),
                byte_size,
                last_access: self.clock,
            },
        );

        self.evict_if_needed(protected);
    }

    fn insert_error(&mut self, path: PathBuf, err: String) {
        self.failed.insert(path, err);
    }

    fn evict_if_needed(&mut self, protected: Option<&Path>) {
        while self.total_bytes > TEXTURE_CACHE_MAX_BYTES && self.map.len() > 1 {
            let oldest_key = self
                .map
                .iter()
                .filter(|(k, _)| Some(k.as_path()) != protected)
                .min_by_key(|(_, v)| v.last_access)
                .map(|(k, _)| k.clone());

            let Some(victim) = oldest_key else {
                break;
            };
            if let Some(removed) = self.map.remove(&victim) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
            }
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.failed.clear();
        self.total_bytes = 0;
    }
}

#[derive(Debug, Clone)]
enum CanvasInteraction {
    None,
    Drawing {
        start_norm: (f32, f32),
        current_norm: (f32, f32),
    },
    Moving {
        box_idx: usize,
        start_raw_norm: (f32, f32),
        orig_box: BBox,
        pre_drag_snapshot: Vec<BBox>,
        moved: bool,
    },
    Resizing {
        box_idx: usize,
        handle: ResizeHandle,
        orig_class_id: u32,
        orig_corners: (f32, f32, f32, f32),
        pre_drag_snapshot: Vec<BBox>,
        resized: bool,
    },
    ScrollingH { grab_offset_px: f32 },
    ScrollingV { grab_offset_px: f32 },
}

#[derive(Debug, Clone)]
enum StatusBannerKind {
    Success,
    Warning,
    Error,
}

#[derive(Debug, Clone)]
struct StatusBanner {
    kind: StatusBannerKind,
    text: String,
}

pub struct LabelRsApp {

    config: AppConfig,
    applied_dark_mode: Option<bool>,

    dataset_root: Option<PathBuf>,
    entries: Vec<ImageEntry>,
    current_idx: Option<usize>,
    classes: Vec<ClassDef>,

    active_class_id: u32,
    active_tool: ActiveTool,
    selected_box: Option<usize>,
    hovered_box: Option<usize>,
    interaction: CanvasInteraction,
    clipboard: BoxClipboard,

    tab_peek_active: bool,
    hide_all_boxes_toggle: bool,

    zoom: f32,
    pan: Vec2,
    lock_zoom: bool,

    annotation_tab: AnnotationTab,
    class_search_query: String,
    focus_class_search_next_frame: bool,
    sidebar_filter: SidebarFilter,
    frame_search_query: String,
    scroll_to_current: bool,

    show_class_manager: bool,
    new_class_name: String,
    new_class_color: [u8; 3],
    new_preset_name: String,
    builtin_presets: Vec<ClassPreset>,

    show_export_modal: bool,
    export_filter: ExportFilter,
    last_export_summary: Option<ExportSummary>,

    show_auto_label_modal: bool,
    yolo_worker: AutoLabelWorker,
    yolo_progress_text: Option<String>,
    yolo_progress_ratio: Option<f32>,

    show_hotkeys_modal: bool,
    rebinding_slot: Option<HotkeySlot>,

    auto_save_status: String,
    banner: Option<StatusBanner>,

    loader: AsyncImageLoader,
    textures: TextureCache,
}

impl LabelRsApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_paths: Vec<PathBuf>) -> Self {
        let config = AppConfig::load();
        apply_theme_visuals(&cc.egui_ctx, config.dark_mode);

        let default_classes = futsal_preset().classes;
        let first_id = default_classes.first().map(|c| c.id).unwrap_or(0);
        let next_col = palette_color(default_classes.len());

        let mut app = Self {
            applied_dark_mode: Some(config.dark_mode),
            config,
            dataset_root: None,
            entries: Vec::new(),
            current_idx: None,
            classes: default_classes,
            active_class_id: first_id,
            active_tool: ActiveTool::Select,
            selected_box: None,
            hovered_box: None,
            interaction: CanvasInteraction::None,
            clipboard: BoxClipboard::default(),
            tab_peek_active: false,
            hide_all_boxes_toggle: false,
            zoom: 1.0,
            pan: Vec2::ZERO,
            lock_zoom: false,
            annotation_tab: AnnotationTab::Classes,
            class_search_query: String::new(),
            focus_class_search_next_frame: false,
            sidebar_filter: SidebarFilter::All,
            frame_search_query: String::new(),
            scroll_to_current: false,
            show_class_manager: false,
            new_class_name: String::new(),
            new_class_color: next_col,
            new_preset_name: String::new(),
            builtin_presets: builtin_presets(),
            show_export_modal: false,
            export_filter: ExportFilter::AllImages,
            last_export_summary: None,
            show_auto_label_modal: false,
            yolo_worker: AutoLabelWorker::new(cc.egui_ctx.clone()),
            yolo_progress_text: None,
            yolo_progress_ratio: None,
            show_hotkeys_modal: false,
            rebinding_slot: None,
            auto_save_status: "Ready".to_string(),
            banner: None,
            loader: AsyncImageLoader::new(cc.egui_ctx.clone()),
            textures: TextureCache::default(),
        };

        if !initial_paths.is_empty() {
            app.import_paths(&initial_paths);
        }

        app
    }

    #[inline]
    fn theme(&self) -> ThemePalette {
        ThemePalette::get(self.config.dark_mode)
    }

    #[inline]
    fn any_modal_open(&self) -> bool {
        self.show_export_modal
            || self.show_class_manager
            || self.show_auto_label_modal
            || self.show_hotkeys_modal
    }

    #[inline]
    fn boxes_temporarily_hidden(&self) -> bool {
        self.tab_peek_active || self.hide_all_boxes_toggle
    }

    fn class_by_id(&self, id: u32) -> Option<&ClassDef> {
        self.classes.iter().find(|c| c.id == id)
    }

    fn class_color(&self, id: u32) -> Color32 {
        self.class_by_id(id)
            .map(ClassDef::color32)
            .unwrap_or_else(|| {
                let c = palette_color(id as usize);
                Color32::from_rgb(c[0], c[1], c[2])
            })
    }

    fn class_name(&self, id: u32) -> String {
        self.class_by_id(id)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| format!("class_{id}"))
    }

    fn class_pill_text_color(&self, id: u32) -> Color32 {
        self.class_by_id(id)
            .map(ClassDef::pill_text_color)
            .unwrap_or(Color32::WHITE)
    }

    fn class_fill_color(&self, id: u32, selected: bool, hovered: bool) -> Color32 {
        self.class_by_id(id)
            .map(|c| c.fill_color(selected, hovered))
            .unwrap_or_else(|| Color32::from_rgba_unmultiplied(147, 51, 234, 24))
    }

    fn is_class_visible(&self, id: u32) -> bool {
        self.class_by_id(id).map(|c| c.visible).unwrap_or(true)
    }

    fn ensure_valid_active_class(&mut self) {
        if !self.classes.iter().any(|c| c.id == self.active_class_id) {
            if let Some(first) = self.classes.first() {
                self.active_class_id = first.id;
            } else {
                self.classes
                    .push(ClassDef::new(0, "object", palette_color(0)));
                self.active_class_id = 0;
            }
        }
    }

    fn apply_preset(&mut self, preset: &ClassPreset) {
        self.classes = preset.classes.clone();
        self.classes.sort_by_key(|c| c.id);
        self.ensure_valid_active_class();
        self.new_class_color = palette_color(self.classes.len());
        self.trigger_auto_save();
        self.set_banner(
            StatusBannerKind::Success,
            format!(
                "Loaded preset '{}' ({} classes).",
                preset.name,
                self.classes.len()
            ),
        );
    }

    fn add_new_class(&mut self) {
        let trimmed = self.new_class_name.trim().to_string();
        let name = if trimmed.is_empty() {
            format!("class_{}", self.classes.len())
        } else {
            trimmed
        };
        let next_id = self
            .classes
            .iter()
            .map(|c| c.id)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);

        self.classes
            .push(ClassDef::new(next_id, name.clone(), self.new_class_color));
        self.classes.sort_by_key(|c| c.id);
        self.active_class_id = next_id;
        self.new_class_name.clear();
        self.new_class_color = palette_color(self.classes.len());
        self.trigger_auto_save();
    }

    fn delete_class_by_id(&mut self, target_id: u32) {
        if self.classes.len() <= 1 {
            self.set_banner(
                StatusBannerKind::Warning,
                "Keep at least 1 class in the project (you can rename it instead).",
            );
            return;
        }
        let deleted_name = self.class_name(target_id);
        self.classes.retain(|c| c.id != target_id);

        let mut removed_boxes = 0usize;
        for entry in &mut self.entries {
            if entry.boxes.iter().any(|b| b.class_id == target_id) {
                entry.push_undo_snapshot();
                let before = entry.boxes.len();
                entry.boxes.retain(|b| b.class_id != target_id);
                removed_boxes += before.saturating_sub(entry.boxes.len());
            }
        }
        self.selected_box = None;
        self.ensure_valid_active_class();
        self.trigger_auto_save();
        self.set_banner(
            StatusBannerKind::Success,
            format!("Deleted class '{deleted_name}' (removed {removed_boxes} boxes)."),
        );
    }

    fn save_current_classes_as_custom_preset(&mut self) {
        let name = self.new_preset_name.trim().to_string();
        if name.is_empty() {
            self.set_banner(
                StatusBannerKind::Warning,
                "Enter a preset name before saving.",
            );
            return;
        }
        self.config
            .custom_presets
            .retain(|p| !p.name.eq_ignore_ascii_case(&name));
        self.config.custom_presets.push(ClassPreset {
            name: name.clone(),
            builtin: false,
            classes: self.classes.clone(),
        });
        let _ = self.config.save();
        self.new_preset_name.clear();
        self.set_banner(
            StatusBannerKind::Success,
            format!(
                "Saved preset '{name}' ({} classes) to OS config.",
                self.classes.len()
            ),
        );
    }

    fn dataset_group_name(&self) -> String {
        self.dataset_root
            .as_deref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "no-project".to_string())
    }

    fn open_folder_dialog(&mut self) {
        if let Some(folder) = rfd::FileDialog::new()
            .set_title("Select Dataset Folder (Images & YOLO .txt / data.yaml)")
            .pick_folder()
        {
            self.import_paths(&[folder]);
        }
    }

    fn open_images_dialog(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .set_title("Select Frame Images")
            .add_filter("Images (.jpg, .jpeg, .png)", &["jpg", "jpeg", "png"])
            .pick_files()
        {
            if !files.is_empty() {
                self.import_paths(&files);
            }
        }
    }

    fn import_classes_from_yaml_dialog(&mut self) {
        let mut dlg = rfd::FileDialog::new()
            .set_title("Import Class List from data.yaml")
            .add_filter("YAML", &["yaml", "yml"]);
        if let Some(root) = &self.dataset_root {
            dlg = dlg.set_directory(root);
        }
        if let Some(path) = dlg.pick_file() {
            match load_classes_from_data_yaml(&path) {
                Ok(loaded_classes) => {
                    let count = loaded_classes.len();
                    self.classes = loaded_classes;
                    self.ensure_valid_active_class();
                    self.trigger_auto_save();
                    self.set_banner(
                        StatusBannerKind::Success,
                        format!("Imported {count} classes from {}.", path.display()),
                    );
                }
                Err(err) => self.set_banner(StatusBannerKind::Error, err),
            }
        }
    }

    fn import_paths(&mut self, paths: &[PathBuf]) {
        if !self.entries.is_empty() {
            let _ = save_workspace_progress(
                self.dataset_root.as_deref(),
                &mut self.entries,
                &self.classes,
                self.current_idx,
                true,
            );
        }

        if paths.len() == 1
            && paths[0].is_file()
            && crate::io::is_yaml_file(&paths[0])
            && !self.entries.is_empty()
        {
            match load_classes_from_data_yaml(&paths[0]) {
                Ok(cls) => {
                    self.classes = cls;
                    self.ensure_valid_active_class();
                    self.trigger_auto_save();
                    self.set_banner(
                        StatusBannerKind::Success,
                        format!("Loaded {} classes from data.yaml.", self.classes.len()),
                    );
                }
                Err(e) => self.set_banner(StatusBannerKind::Error, e),
            }
            return;
        }

        match load_dataset_from_paths(paths, &self.classes) {
            Ok(loaded) => {
                self.textures.clear();
                self.dataset_root = loaded.root_dir;
                self.entries = loaded.entries;
                self.classes = loaded.classes;
                self.ensure_valid_active_class();
                self.last_export_summary = None;
                self.selected_box = None;
                self.hovered_box = None;
                self.interaction = CanvasInteraction::None;
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;

                let ts = current_hms_string();
                if let Some(root) = &self.dataset_root {
                    self.config
                        .record_recent_project(root, self.entries.len(), ts.clone());
                }

                let start_idx = loaded
                    .last_selected_key
                    .as_deref()
                    .and_then(|key| self.entries.iter().position(|e| e.rel_key == key))
                    .unwrap_or(0);

                self.select_image_index(start_idx);

                let total = self.entries.len();
                let mut msg = format!(
                    "Loaded {total} images ({} classes from {}).",
                    self.classes.len(),
                    loaded.classes_source_note
                );
                if loaded.restored_count > 0 {
                    msg.push_str(&format!(
                        " Restored {} saved frames.",
                        loaded.restored_count
                    ));
                }
                if loaded.skipped_label_lines > 0 {
                    msg.push_str(&format!(
                        " Skipped {} malformed label lines.",
                        loaded.skipped_label_lines
                    ));
                }
                self.auto_save_status = format!("Saved {ts}");
                self.set_banner(StatusBannerKind::Success, msg);
            }
            Err(err) => self.set_banner(StatusBannerKind::Error, err),
        }
    }

    fn save_now(&mut self, sync_all_txt: bool, explicit_user_save: bool) {
        let _ = self.config.save();

        if self.entries.is_empty() {
            if explicit_user_save {
                self.set_banner(
                    StatusBannerKind::Success,
                    "Saved global app preferences to OS config.",
                );
            }
            return;
        }

        match save_workspace_progress(
            self.dataset_root.as_deref(),
            &mut self.entries,
            &self.classes,
            self.current_idx,
            sync_all_txt,
        ) {
            Ok((ws_path, txt_count)) => {
                let ts = current_hms_string();
                self.auto_save_status = format!("Saved {ts}");
                if explicit_user_save {
                    let folder_display = ws_path
                        .parent()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| ".".to_string());
                    self.set_banner(
                        StatusBannerKind::Success,
                        format!(
                            "Saved all progress at {ts} ({txt_count} YOLO .txt files + {WORKSPACE_SAVE_FILENAME} in {folder_display})."
                        ),
                    );
                }
            }
            Err(err) => {
                self.auto_save_status = "Save failed!".to_string();
                self.set_banner(StatusBannerKind::Error, format!("Save error: {err}"));
            }
        }
    }

    #[inline]
    fn trigger_auto_save(&mut self) {
        self.save_now(false, false);
    }

    fn confirm_and_deselect_box(&mut self) {
        if self.selected_box.is_some() {
            self.selected_box = None;
            self.hovered_box = None;
            self.interaction = CanvasInteraction::None;
            self.trigger_auto_save();
        }
    }

    fn undo_current_image(&mut self) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        let mut did_undo = false;
        let mut new_len = 0usize;
        if let Some(entry) = self.entries.get_mut(cur_idx) {
            did_undo = entry.undo();
            new_len = entry.boxes.len();
        }
        if did_undo {
            if let Some(sel) = self.selected_box {
                if sel >= new_len {
                    self.selected_box = None;
                }
            }
            self.trigger_auto_save();
        }
    }

    fn redo_current_image(&mut self) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        let mut did_redo = false;
        let mut new_len = 0usize;
        if let Some(entry) = self.entries.get_mut(cur_idx) {
            did_redo = entry.redo();
            new_len = entry.boxes.len();
        }
        if did_redo {
            if let Some(sel) = self.selected_box {
                if sel >= new_len {
                    self.selected_box = None;
                }
            }
            self.trigger_auto_save();
        }
    }

    fn copy_boxes_to_clipboard(&mut self, force_all: bool) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        let entry = &self.entries[cur_idx];
        if !force_all {
            if let Some(sel_idx) = self.selected_box {
                if let Some(&b) = entry.boxes.get(sel_idx) {
                    self.clipboard = BoxClipboard {
                        boxes: vec![b],
                        source_frame_idx: Some(cur_idx),
                    };
                    let cname = self.class_name(b.class_id);
                    self.set_banner(
                        StatusBannerKind::Success,
                        format!("Copied 1 box ({cname}) to clipboard [Ctrl+V to paste]."),
                    );
                    return;
                }
            }
        }

        if entry.boxes.is_empty() {
            self.set_banner(StatusBannerKind::Warning, "Current frame has 0 boxes to copy.");
            return;
        }
        self.clipboard = BoxClipboard {
            boxes: entry.boxes.clone(),
            source_frame_idx: Some(cur_idx),
        };
        self.set_banner(
            StatusBannerKind::Success,
            format!(
                "Copied all {} boxes from frame #{} [Ctrl+V to paste].",
                self.clipboard.boxes.len(),
                cur_idx + 1
            ),
        );
    }

    fn paste_boxes_from_clipboard(&mut self) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        if self.clipboard.boxes.is_empty() {
            self.set_banner(
                StatusBannerKind::Warning,
                "Clipboard is empty. Select a box (or frame) and press Ctrl+C first.",
            );
            return;
        }

        let same_frame = self.clipboard.source_frame_idx == Some(cur_idx);
        let to_paste: Vec<BBox> = self
            .clipboard
            .boxes
            .iter()
            .map(|b| {
                if same_frame {
                    b.translated_clamped(0.018, 0.018)
                } else {
                    *b
                }
            })
            .collect();

        let count = to_paste.len();
        let entry = &mut self.entries[cur_idx];
        entry.push_undo_snapshot();
        let first_new_idx = entry.boxes.len();
        entry.boxes.extend(to_paste);

        if count == 1 {
            self.selected_box = Some(first_new_idx);
        } else {
            self.selected_box = None;
        }

        self.clipboard.source_frame_idx = Some(cur_idx);
        self.trigger_auto_save();
        self.set_banner(
            StatusBannerKind::Success,
            format!("Pasted {count} box(es) [Ctrl+Z to undo]."),
        );
    }

    fn copy_boxes_from_previous_frame(&mut self) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        if cur_idx == 0 {
            self.set_banner(
                StatusBannerKind::Warning,
                "Already at the first frame (#1) — no previous frame to copy from.",
            );
            return;
        }

        let prev_boxes = self.entries[cur_idx - 1].boxes.clone();
        if prev_boxes.is_empty() {
            self.set_banner(
                StatusBannerKind::Warning,
                format!("Previous frame (#{}) has 0 boxes.", cur_idx),
            );
            return;
        }

        let entry = &mut self.entries[cur_idx];
        let mut newly_added = 0usize;
        let mut candidate_additions = Vec::new();
        for pb in prev_boxes {
            let duplicate = entry.boxes.iter().any(|eb| {
                eb.class_id == pb.class_id
                    && (eb.x_center - pb.x_center).abs() < 1e-4
                    && (eb.y_center - pb.y_center).abs() < 1e-4
                    && (eb.width - pb.width).abs() < 1e-4
                    && (eb.height - pb.height).abs() < 1e-4
            });
            if !duplicate {
                candidate_additions.push(pb);
                newly_added += 1;
            }
        }

        if newly_added == 0 {
            self.set_banner(
                StatusBannerKind::Warning,
                "All boxes from previous frame are already present in this frame.",
            );
            return;
        }

        entry.push_undo_snapshot();
        entry.boxes.extend(candidate_additions);
        self.selected_box = None;
        self.trigger_auto_save();
        self.set_banner(
            StatusBannerKind::Success,
            format!(
                "Copied {newly_added} box(es) from previous frame #{} [Ctrl+Z to undo].",
                cur_idx
            ),
        );
    }

    fn run_roboflow_export(&mut self) {
        if self.entries.is_empty() {
            self.set_banner(StatusBannerKind::Warning, "Load images before exporting.");
            return;
        }

        if self.export_filter == ExportFilter::ReviewedOnly
            && !self.entries.iter().any(|e| e.status.is_reviewed())
        {
            self.set_banner(
                StatusBannerKind::Warning,
                "0 images are marked Reviewed yet. Mark frames with [R] or choose 'All images'.",
            );
            return;
        }

        let mut dlg = rfd::FileDialog::new()
            .set_title("Choose Output Directory for Roboflow YOLOv8/YOLOv11 Export");
        if let Some(root) = &self.dataset_root {
            if let Some(parent) = root.parent() {
                dlg = dlg.set_directory(parent);
            }
        }

        let Some(output_dir) = dlg.pick_folder() else {
            return;
        };

        let opts = ExportOptions {
            output_dir,
            filter: self.export_filter,
        };

        match export_for_roboflow(&self.entries, &self.classes, &opts) {
            Ok(summary) => {
                let mut msg = format!(
                    "Exported {} images & {} boxes ({} background .txt, {} classes) to {}",
                    summary.exported_images,
                    summary.exported_boxes,
                    summary.empty_background_images,
                    self.classes.len(),
                    summary.output_dir.display()
                );
                if summary.skipped_corrupt_boxes > 0 {
                    msg.push_str(&format!(
                        " (filtered {} invalid boxes)",
                        summary.skipped_corrupt_boxes
                    ));
                }
                self.last_export_summary = Some(summary);
                self.show_export_modal = false;
                self.set_banner(StatusBannerKind::Success, msg);
            }
            Err(err) => self.set_banner(StatusBannerKind::Error, err),
        }
    }

    fn set_banner(&mut self, kind: StatusBannerKind, text: impl Into<String>) {
        self.banner = Some(StatusBanner {
            kind,
            text: text.into(),
        });
    }

    fn select_image_index(&mut self, idx: usize) {
        if idx >= self.entries.len() {
            return;
        }
        let changed = self.current_idx != Some(idx);
        self.current_idx = Some(idx);
        self.selected_box = None;
        self.hovered_box = None;
        self.interaction = CanvasInteraction::None;
        if changed && !self.lock_zoom {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
        self.scroll_to_current = true;
        self.schedule_prefetch(idx);
        if changed {
            self.trigger_auto_save();
        }
    }

    fn schedule_prefetch(&self, active_idx: usize) {
        if self.entries.is_empty() {
            return;
        }
        let mut targets = Vec::with_capacity(6);
        if let Some(cur) = self.entries.get(active_idx) {
            targets.push(cur.image_path.clone());
        }
        if let Some(next_unrev) = self.find_next_unreviewed_from(active_idx) {
            targets.push(self.entries[next_unrev].image_path.clone());
        }
        for offset in [1isize, 2, -1, 3] {
            let candidate = active_idx as isize + offset;
            if candidate >= 0 && (candidate as usize) < self.entries.len() {
                targets.push(self.entries[candidate as usize].image_path.clone());
            }
        }
        self.loader.request_prioritized(targets, &self.textures);
    }

    fn find_next_unreviewed_from(&self, from_idx: usize) -> Option<usize> {
        let len = self.entries.len();
        if len == 0 {
            return None;
        }
        for step in 1..=len {
            let idx = (from_idx + step) % len;
            if !self.entries[idx].status.is_reviewed() {
                return Some(idx);
            }
        }
        None
    }

    fn filtered_frame_indices(&self) -> Vec<usize> {
        let q = self.frame_search_query.trim().to_ascii_lowercase();
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                let status_ok = match self.sidebar_filter {
                    SidebarFilter::All => true,
                    SidebarFilter::Unreviewed => !entry.status.is_reviewed(),
                    SidebarFilter::Reviewed => entry.status.is_reviewed(),
                };
                if !status_ok {
                    return false;
                }
                q.is_empty() || entry.file_name.to_ascii_lowercase().contains(&q)
            })
            .map(|(i, _)| i)
            .collect()
    }

    fn step_image(&mut self, delta: isize) {
        if self.entries.is_empty() {
            return;
        }
        let visible = self.filtered_frame_indices();
        if visible.is_empty() {
            if let Some(cur) = self.current_idx {
                let next = (cur as isize + delta).clamp(0, self.entries.len() as isize - 1) as usize;
                self.select_image_index(next);
            }
            return;
        }
        let Some(cur) = self.current_idx else {
            self.select_image_index(visible[0]);
            return;
        };
        if let Some(pos) = visible.iter().position(|&idx| idx == cur) {
            let next_pos = (pos as isize + delta).clamp(0, visible.len() as isize - 1) as usize;
            self.select_image_index(visible[next_pos]);
        } else {
            self.select_image_index(visible[0]);
        }
    }

    fn mark_current_reviewed_and_advance(&mut self) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        if let Some(entry) = self.entries.get_mut(cur_idx) {
            entry.status = ReviewStatus::Reviewed;
        }
        self.trigger_auto_save();

        if let Some(next_unrev) = self.find_next_unreviewed_from(cur_idx) {
            self.select_image_index(next_unrev);
        } else {
            let total = self.entries.len();
            self.set_banner(
                StatusBannerKind::Success,
                format!("All {total} frames reviewed! Ready to Export for Roboflow."),
            );
        }
    }

    fn toggle_current_review_status(&mut self) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        if let Some(entry) = self.entries.get_mut(cur_idx) {
            entry.status = match entry.status {
                ReviewStatus::Unreviewed => ReviewStatus::Reviewed,
                ReviewStatus::Reviewed => ReviewStatus::Unreviewed,
            };
        }
        self.trigger_auto_save();
    }

    fn assign_or_select_class(&mut self, class_id: u32) {
        if let Some(cls) = self.classes.iter_mut().find(|c| c.id == class_id) {
            cls.visible = true;
        }
        if let (Some(cur_idx), Some(box_idx)) = (self.current_idx, self.selected_box) {
            let mut changed = false;
            if let Some(entry) = self.entries.get_mut(cur_idx) {
                if let Some(b) = entry.boxes.get(box_idx) {
                    if b.class_id != class_id {
                        entry.push_undo_snapshot();
                        entry.boxes[box_idx].class_id = class_id;
                        changed = true;
                    }
                }
            }
            if changed {
                self.trigger_auto_save();
            }
        } else {
            self.active_class_id = class_id;
        }
    }

    fn delete_selected_box(&mut self) {
        let (Some(cur_idx), Some(box_idx)) = (self.current_idx, self.selected_box) else {
            return;
        };
        let mut deleted = false;
        if let Some(entry) = self.entries.get_mut(cur_idx) {
            if box_idx < entry.boxes.len() {
                entry.push_undo_snapshot();
                entry.boxes.remove(box_idx);
                deleted = true;
            }
        }
        self.selected_box = None;
        if deleted {
            self.trigger_auto_save();
        }
    }

    fn delete_box_at(&mut self, box_idx: usize) {
        let Some(cur_idx) = self.current_idx else {
            return;
        };
        let mut deleted = false;
        if let Some(entry) = self.entries.get_mut(cur_idx) {
            if box_idx < entry.boxes.len() {
                entry.push_undo_snapshot();
                entry.boxes.remove(box_idx);
                deleted = true;
            }
        }
        if self.selected_box == Some(box_idx) {
            self.selected_box = None;
        } else if let Some(sel) = self.selected_box {
            if sel > box_idx {
                self.selected_box = Some(sel - 1);
            }
        }
        if deleted {
            self.trigger_auto_save();
        }
    }

    fn handle_keyboard_shortcuts(&mut self, ctx: &Context) {
        if self.any_modal_open() {
            self.tab_peek_active = false;

            if let Some(slot) = self.rebinding_slot {
                let mut cancel_rebind = false;
                let mut captured: Option<BindableKey> = None;
                ctx.input(|i| {
                    if i.key_pressed(Key::Escape) {
                        cancel_rebind = true;
                        return;
                    }
                    for &(k, _, _) in BINDABLE_KEY_TABLE {
                        if i.key_pressed(k) {
                            captured = BindableKey::from_egui_key(k);
                            break;
                        }
                    }
                });
                if cancel_rebind {
                    self.rebinding_slot = None;
                } else if let Some(new_key) = captured {
                    self.apply_hotkey_rebind(slot, new_key);
                    self.rebinding_slot = None;
                }
                return;
            }

            if ctx.input(|i| i.key_pressed(Key::Escape)) {
                self.show_export_modal = false;
                self.show_class_manager = false;
                self.show_auto_label_modal = false;
                self.show_hotkeys_modal = false;
            }
            return;
        }

        if ctx.wants_keyboard_input() {
            self.tab_peek_active = false;
            if ctx.input(|i| i.key_pressed(Key::Escape)) {
                ctx.memory_mut(|m| m.surrender_focus(Id::NULL));
            }
            return;
        }

        let hk = self.config.hotkeys.clone();
        let peek_key = hk.peek_raw_hold.0;
        let peek_down = ctx.input_mut(|i| {
            let down = i.key_down(peek_key);
            if down && peek_key == Key::Tab {
                i.events
                    .retain(|ev| !matches!(ev, Event::Key { key: Key::Tab, .. }));
            }
            down
        });
        self.tab_peek_active = peek_down;

        let mut shortcut_slot: Option<usize> = None;
        let mut prev_img = false;
        let mut next_img = false;
        let mut toggle_draw = false;
        let mut select_tool = false;
        let mut pan_tool = false;
        let mut trigger_auto_label = false;
        let mut delete_box = false;
        let mut undo = false;
        let mut redo = false;
        let mut copy_cmd = false;
        let mut copy_all_cmd = false;
        let mut paste_cmd = false;
        let mut copy_prev_frame = false;
        let mut save_explicit = false;
        let mut mark_reviewed = false;
        let mut reset_view = false;
        let mut toggle_labels = false;
        let mut toggle_focus = false;
        let mut toggle_theme = false;
        let mut focus_class_search = false;
        let mut confirm_enter = false;
        let mut escape = false;

        ctx.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            let shift = i.modifiers.shift;

            if cmd && shift && i.key_pressed(hk.ctrl_undo.0) {
                redo = true;
                return;
            }
            if cmd && i.key_pressed(hk.ctrl_redo.0) {
                redo = true;
                return;
            }
            if cmd && i.key_pressed(hk.ctrl_undo.0) {
                undo = true;
                return;
            }
            if cmd && i.key_pressed(hk.ctrl_save.0) {
                save_explicit = true;
                return;
            }
            if cmd && shift && i.key_pressed(hk.ctrl_copy.0) {
                copy_all_cmd = true;
                return;
            }
            if cmd && i.key_pressed(hk.ctrl_copy.0) {
                copy_cmd = true;
                return;
            }
            if cmd && i.key_pressed(hk.ctrl_paste.0) {
                paste_cmd = true;
                return;
            }

            for ev in &i.events {
                match ev {
                    Event::Copy if hk.ctrl_copy.0 == Key::C => {
                        if shift {
                            copy_all_cmd = true;
                        } else {
                            copy_cmd = true;
                        }
                    }
                    Event::Paste(_) if hk.ctrl_paste.0 == Key::V => {
                        paste_cmd = true;
                    }
                    _ => {}
                }
            }

            if !cmd && !i.modifiers.alt {
                const DIGIT_KEYS: [Key; 9] = [
                    Key::Num1,
                    Key::Num2,
                    Key::Num3,
                    Key::Num4,
                    Key::Num5,
                    Key::Num6,
                    Key::Num7,
                    Key::Num8,
                    Key::Num9,
                ];
                for (slot, &k) in DIGIT_KEYS.iter().enumerate() {
                    if i.key_pressed(k) {
                        shortcut_slot = Some(slot);
                        break;
                    }
                }

                if i.key_pressed(hk.prev_frame.0) || i.key_pressed(Key::ArrowLeft) {
                    prev_img = true;
                }
                if i.key_pressed(hk.next_frame.0) || i.key_pressed(Key::ArrowRight) {
                    next_img = true;
                }
                if i.key_pressed(hk.draw_tool.0) {
                    toggle_draw = true;
                }
                if i.key_pressed(hk.select_tool.0) {
                    select_tool = true;
                }
                if i.key_pressed(hk.pan_tool.0) {
                    pan_tool = true;
                }
                if i.key_pressed(hk.auto_label_frame.0) {
                    trigger_auto_label = true;
                }
                if i.key_pressed(hk.copy_prev_frame.0) {
                    copy_prev_frame = true;
                }
                if i.key_pressed(hk.delete_box.0) || i.key_pressed(Key::Backspace) {
                    delete_box = true;
                }
                if i.key_pressed(hk.review_and_next.0) {
                    mark_reviewed = true;
                }
                if i.key_pressed(hk.fit_view.0) || i.key_pressed(Key::Num0) {
                    reset_view = true;
                }
                if i.key_pressed(hk.toggle_labels.0) {
                    toggle_labels = true;
                }
                if i.key_pressed(hk.toggle_spotlight.0) {
                    toggle_focus = true;
                }
                if i.key_pressed(hk.toggle_theme.0) {
                    toggle_theme = true;
                }
                if i.key_pressed(hk.search_class.0) {
                    focus_class_search = true;
                }
                if i.key_pressed(hk.confirm_box.0) {
                    confirm_enter = true;
                }
                if i.key_pressed(Key::Escape) {
                    escape = true;
                }
            }
        });

        if trigger_auto_label {
            self.run_or_open_auto_label_for_current_frame();
        }

        if save_explicit {
            self.save_now(true, true);
        }
        if undo {
            self.undo_current_image();
        }
        if redo {
            self.redo_current_image();
        }
        if copy_all_cmd {
            self.copy_boxes_to_clipboard(true);
        } else if copy_cmd {
            self.copy_boxes_to_clipboard(false);
        }
        if paste_cmd {
            self.paste_boxes_from_clipboard();
        }
        if copy_prev_frame {
            self.copy_boxes_from_previous_frame();
        }
        if let Some(slot) = shortcut_slot {
            if let Some(cls) = self.classes.get(slot) {
                let cid = cls.id;
                self.assign_or_select_class(cid);
            }
        }
        if focus_class_search {
            self.annotation_tab = AnnotationTab::Classes;
            self.focus_class_search_next_frame = true;
        }
        if select_tool {
            self.active_tool = ActiveTool::Select;
        }
        if pan_tool {
            self.active_tool = if self.active_tool == ActiveTool::Pan {
                ActiveTool::Select
            } else {
                ActiveTool::Pan
            };
        }
        if toggle_draw {
            self.active_tool = if self.active_tool == ActiveTool::Draw {
                ActiveTool::Select
            } else {
                self.selected_box = None;
                ActiveTool::Draw
            };
        }
        if confirm_enter {
            self.confirm_and_deselect_box();
        }
        if delete_box {
            self.delete_selected_box();
        }
        if prev_img {
            self.step_image(-1);
        } else if next_img {
            self.step_image(1);
        }
        if mark_reviewed {
            self.mark_current_reviewed_and_advance();
        }
        if reset_view {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
        if toggle_labels {
            self.config.show_all_labels = !self.config.show_all_labels;
            let _ = self.config.save();
        }
        if toggle_focus {
            self.config.focus_dim = !self.config.focus_dim;
            let _ = self.config.save();
        }
        if toggle_theme {
            self.config.dark_mode = !self.config.dark_mode;
            let _ = self.config.save();
        }
        if escape {
            if !matches!(self.interaction, CanvasInteraction::None) {
                self.interaction = CanvasInteraction::None;
            } else if self.selected_box.is_some() {
                self.selected_box = None;
            } else if self.active_tool != ActiveTool::Select {
                self.active_tool = ActiveTool::Select;
            }
        }
    }

    fn poll_decoded_images(&mut self, ctx: &Context) {
        let protected_path = self
            .current_idx
            .and_then(|i| self.entries.get(i))
            .map(|e| e.image_path.clone());

        while let Ok(msg) = self.loader.rx.try_recv() {
            match msg.result {
                Ok(color_image) => {
                    for entry in &mut self.entries {
                        if entry.image_path == msg.path {
                            entry.dimensions = Some((msg.width, msg.height));
                        }
                    }
                    self.textures.insert(
                        ctx,
                        msg.path,
                        msg.width,
                        msg.height,
                        color_image,
                        protected_path.as_deref(),
                    );
                }
                Err(err) => {
                    self.textures.insert_error(msg.path, err);
                }
            }
        }
    }

    fn handle_drag_and_drop(&mut self, ctx: &Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.import_paths(&dropped);
        }
    }

    fn render_top_header(&mut self, ctx: &Context) {
        let t = self.theme();

        egui::TopBottomPanel::top("lrs_top_header")
            .exact_height(48.0)
            .frame(
                egui::Frame::none()
                    .fill(t.bg_panel)
                    .inner_margin(Margin::symmetric(12.0, 6.0))
                    .stroke(Stroke::new(1.0_f32, t.border)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    egui::Frame::none()
                        .fill(t.purple_soft)
                        .rounding(Rounding::same(6.0))
                        .inner_margin(Margin::symmetric(8.0, 4.0))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("label-rs")
                                    .strong()
                                    .size(13.0)
                                    .color(t.purple),
                            );
                        });

                    ui.add_space(3.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Open Folder").size(12.0).color(t.text_primary),
                            )
                            .fill(t.bg_pill)
                            .stroke(Stroke::new(1.0_f32, t.border))
                            .rounding(Rounding::same(6.0)),
                        )
                        .clicked()
                    {
                        self.open_folder_dialog();
                    }

                    let mut open_recent_path: Option<PathBuf> = None;
                    let mut open_images_clicked = false;
                    ui.menu_button(
                        RichText::new("Recent").size(12.0).color(t.text_primary),
                        |ui| {
                            ui.set_min_width(250.0);
                            if ui.button("Open Individual Images...").clicked() {
                                open_images_clicked = true;
                                ui.close_menu();
                            }
                            ui.separator();
                            if self.config.recent_projects.is_empty() {
                                ui.label(
                                    RichText::new("No recent projects yet")
                                        .size(11.5)
                                        .color(t.text_muted),
                                );
                            } else {
                                for rp in &self.config.recent_projects {
                                    let label = format!("{}  ({} imgs)", rp.name, rp.frame_count);
                                    if ui
                                        .button(RichText::new(label).size(12.0))
                                        .on_hover_text(rp.path.display().to_string())
                                        .clicked()
                                    {
                                        open_recent_path = Some(rp.path.clone());
                                        ui.close_menu();
                                    }
                                }
                            }
                        },
                    );
                    if open_images_clicked {
                        self.open_images_dialog();
                    }
                    if let Some(p) = open_recent_path {
                        self.import_paths(&[p]);
                    }

                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(format!("Classes ({})", self.classes.len()))
                                    .size(12.0)
                                    .color(t.purple),
                            )
                            .fill(t.purple_soft)
                            .stroke(Stroke::new(1.0_f32, t.purple_border))
                            .rounding(Rounding::same(6.0)),
                        )
                        .on_hover_text("Open Dynamic Class Manager & Presets")
                        .clicked()
                    {
                        self.show_class_manager = !self.show_class_manager;
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    let has_imgs = !self.entries.is_empty();
                    if ui
                        .add_enabled(
                            has_imgs,
                            egui::Button::new(RichText::new("◀").size(12.0).color(t.text_primary))
                                .fill(t.bg_pill)
                                .rounding(Rounding::same(5.0))
                                .min_size(Vec2::new(26.0, 28.0)),
                        )
                        .on_hover_text("Previous frame [A / ←]")
                        .clicked()
                    {
                        self.step_image(-1);
                    }

                    if let Some(cur_idx) = self.current_idx {
                        let entry = &self.entries[cur_idx];
                        ui.label(
                            RichText::new(format!("{} / {}", cur_idx + 1, self.entries.len()))
                                .strong()
                                .size(12.5)
                                .color(t.text_primary),
                        );
                        ui.label(
                            RichText::new(truncate_filename(&entry.file_name, 22))
                                .size(12.0)
                                .color(t.text_muted),
                        );
                    } else {
                        ui.label(
                            RichText::new("No dataset open")
                                .size(12.0)
                                .color(t.text_muted),
                        );
                    }

                    if ui
                        .add_enabled(
                            has_imgs,
                            egui::Button::new(RichText::new("▶").size(12.0).color(t.text_primary))
                                .fill(t.bg_pill)
                                .rounding(Rounding::same(5.0))
                                .min_size(Vec2::new(26.0, 28.0)),
                        )
                        .on_hover_text("Next frame [D / →]")
                        .clicked()
                    {
                        self.step_image(1);
                    }

                    let can_copy_prev = self
                        .current_idx
                        .map(|idx| idx > 0 && !self.entries[idx - 1].boxes.is_empty())
                        .unwrap_or(false);
                    if ui
                        .add_enabled(
                            can_copy_prev,
                            egui::Button::new(
                                RichText::new("Copy Prev [B]")
                                    .size(11.5)
                                    .color(t.text_primary),
                            )
                            .fill(t.bg_pill)
                            .stroke(Stroke::new(1.0_f32, t.border))
                            .rounding(Rounding::same(6.0))
                            .min_size(Vec2::new(0.0, 28.0)),
                        )
                        .on_hover_text(
                            "Copy all bounding boxes from the previous frame into this frame [B]",
                        )
                        .clicked()
                    {
                        self.copy_boxes_from_previous_frame();
                    }

                    if let Some(cur_idx) = self.current_idx {
                        let status = self.entries[cur_idx].status;
                        let (pill_txt, pill_bg, pill_fg) = match status {
                            ReviewStatus::Reviewed => ("Reviewed", t.green_bg, t.green_fg),
                            ReviewStatus::Unreviewed => ("Todo", t.amber_bg, t.amber_fg),
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(pill_txt).strong().size(11.2).color(pill_fg),
                                )
                                .fill(pill_bg)
                                .rounding(Rounding::same(12.0)),
                            )
                            .clicked()
                        {
                            self.toggle_current_review_status();
                        }

                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Review & Next [R]")
                                        .strong()
                                        .size(11.8)
                                        .color(Color32::WHITE),
                                )
                                .fill(t.green_solid)
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(0.0, 28.0)),
                            )
                            .clicked()
                        {
                            self.mark_current_reviewed_and_advance();
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let export_btn = egui::Button::new(
                            RichText::new("Export YOLO")
                                .strong()
                                .size(12.0)
                                .color(Color32::WHITE),
                        )
                        .fill(t.purple)
                        .rounding(Rounding::same(6.0))
                        .min_size(Vec2::new(105.0, 30.0));

                        if ui
                            .add_enabled(has_imgs, export_btn)
                            .on_hover_text(
                                "Export Roboflow-compatible images/, labels/, and data.yaml",
                            )
                            .clicked()
                        {
                            self.show_export_modal = true;
                        }

                        let theme_label = if self.config.dark_mode {
                            "Light"
                        } else {
                            "Dark"
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(theme_label).size(11.8).color(t.text_primary),
                                )
                                .fill(t.bg_pill)
                                .stroke(Stroke::new(1.0_f32, t.border))
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(44.0, 30.0)),
                            )
                            .on_hover_text(format!(
                                "Toggle Dark / Light Mode [{}]",
                                self.config.hotkeys.toggle_theme.label()
                            ))
                            .clicked()
                        {
                            self.config.dark_mode = !self.config.dark_mode;
                            let _ = self.config.save();
                        }

                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Hotkeys").size(11.8).color(t.text_primary),
                                )
                                .fill(t.bg_pill)
                                .stroke(Stroke::new(1.0_f32, t.border))
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(62.0, 30.0)),
                            )
                            .on_hover_text("Customize all keyboard shortcuts")
                            .clicked()
                        {
                            self.show_hotkeys_modal = !self.show_hotkeys_modal;
                            self.rebinding_slot = None;
                        }

                        let auto_btn_txt = if self.yolo_worker.is_busy() {
                            "Auto Label..."
                        } else {
                            "Auto Label"
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(auto_btn_txt)
                                        .strong()
                                        .size(11.8)
                                        .color(Color32::WHITE),
                                )
                                .fill(t.purple)
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(96.0, 30.0)),
                            )
                            .on_hover_text(format!(
                                "Open YOLO Auto Label dialog (or press [{}] to detect current frame)",
                                self.config.hotkeys.auto_label_frame.label()
                            ))
                            .clicked()
                        {
                            self.show_auto_label_modal = !self.show_auto_label_modal;
                        }

                        if ui
                            .add_enabled(
                                has_imgs,
                                egui::Button::new(
                                    RichText::new("Save [Ctrl+S]")
                                        .strong()
                                        .size(11.8)
                                        .color(t.green_fg),
                                )
                                .fill(t.green_bg)
                                .stroke(Stroke::new(1.0_f32, t.green_fg))
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(96.0, 30.0)),
                            )
                            .clicked()
                        {
                            self.save_now(true, true);
                        }

                        ui.label(
                            RichText::new(&self.auto_save_status)
                                .size(10.8)
                                .color(t.text_muted),
                        );
                    });
                });
            });
    }

    fn render_bottom_bar(&mut self, ctx: &Context) {
        let t = self.theme();

        egui::TopBottomPanel::bottom("lrs_bottom_bar")
            .exact_height(28.0)
            .frame(
                egui::Frame::none()
                    .fill(t.bg_panel)
                    .inner_margin(Margin::symmetric(14.0, 4.0))
                    .stroke(Stroke::new(1.0_f32, t.border)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    if let Some(banner) = &self.banner {
                        let color = match banner.kind {
                            StatusBannerKind::Success => t.green_fg,
                            StatusBannerKind::Warning => t.amber_fg,
                            StatusBannerKind::Error => t.red_fg,
                        };
                        ui.label(RichText::new(&banner.text).strong().size(12.0).color(color));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("Dismiss").clicked() {
                                self.banner = None;
                            }
                        });
                    } else {
                        let hk = &self.config.hotkeys;
                        let summary = format!(
                            "1-9: Class   {}: Search   {}: Draw   {}: Auto Label   {}: Confirm   {}: Copy Prev   Ctrl+{}/{}: Copy/Paste   Ctrl+{}/{}: Undo/Redo   Hold {}: Peek   {}: Review & Next",
                            hk.search_class.label(),
                            hk.draw_tool.label(),
                            hk.auto_label_frame.label(),
                            hk.confirm_box.label(),
                            hk.copy_prev_frame.label(),
                            hk.ctrl_copy.label(),
                            hk.ctrl_paste.label(),
                            hk.ctrl_undo.label(),
                            hk.ctrl_redo.label(),
                            hk.peek_raw_hold.label(),
                            hk.review_and_next.label(),
                        );
                        ui.label(RichText::new(summary).size(11.2).color(t.text_muted));
                    }
                });
            });
    }

    fn render_left_sidebar(&mut self, ctx: &Context) {
        let t = self.theme();

        egui::SidePanel::left("lrs_left_sidebar")
            .default_width(295.0)
            .width_range(260.0..=400.0)
            .frame(
                egui::Frame::none()
                    .fill(t.bg_panel)
                    .inner_margin(Margin::same(0.0))
                    .stroke(Stroke::new(1.0_f32, t.border)),
            )
            .show(ctx, |ui| {
                let total_h = ui.available_height();
                let top_h = (total_h * 0.48).clamp(245.0, 440.0);

                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width(), top_h),
                    Layout::top_down(Align::LEFT),
                    |ui| {
                        egui::Frame::none()
                            .inner_margin(Margin::symmetric(12.0, 10.0))
                            .show(ui, |ui| {
                                self.render_annotations_section(ui);
                            });
                    },
                );

                let div_y = ui.cursor().top();
                let x_range = ui.max_rect().x_range();
                ui.painter().line_segment(
                    [Pos2::new(x_range.min, div_y), Pos2::new(x_range.max, div_y)],
                    Stroke::new(1.0_f32, t.border),
                );

                egui::Frame::none()
                    .inner_margin(Margin::symmetric(12.0, 10.0))
                    .show(ui, |ui| {
                        self.render_frames_section(ui);
                    });
            });
    }

    fn render_annotations_section(&mut self, ui: &mut Ui) {
        let t = self.theme();
        let cur_boxes: Vec<BBox> = self
            .current_idx
            .and_then(|i| self.entries.get(i))
            .map(|e| e.boxes.clone())
            .unwrap_or_default();
        let cur_dims = self
            .current_idx
            .and_then(|i| self.entries.get(i))
            .and_then(|e| e.dimensions);

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Annotations")
                    .strong()
                    .size(15.5)
                    .color(t.text_primary),
            );
            egui::Frame::none()
                .fill(t.bg_pill)
                .rounding(Rounding::same(10.0))
                .inner_margin(Margin::symmetric(7.0, 2.0))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!("{}", cur_boxes.len()))
                            .size(11.2)
                            .strong()
                            .color(t.text_muted),
                    );
                });

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("+ Edit Classes")
                                .size(11.2)
                                .strong()
                                .color(t.purple),
                        )
                        .fill(t.purple_soft)
                        .rounding(Rounding::same(5.0)),
                    )
                    .clicked()
                {
                    self.show_class_manager = true;
                }

                let mut chosen_preset: Option<ClassPreset> = None;
                ui.menu_button(
                    RichText::new("Presets").size(11.2).color(t.text_primary),
                    |ui| {
                        ui.label(
                            RichText::new("Built-in Presets")
                                .strong()
                                .size(11.0)
                                .color(t.text_muted),
                        );
                        for pre in &self.builtin_presets {
                            if ui.button(&pre.name).clicked() {
                                chosen_preset = Some(pre.clone());
                                ui.close_menu();
                            }
                        }
                        if !self.config.custom_presets.is_empty() {
                            ui.separator();
                            ui.label(
                                RichText::new("Saved Presets")
                                    .strong()
                                    .size(11.0)
                                    .color(t.text_muted),
                            );
                            for pre in &self.config.custom_presets {
                                if ui
                                    .button(format!("{} ({})", pre.name, pre.classes.len()))
                                    .clicked()
                                {
                                    chosen_preset = Some(pre.clone());
                                    ui.close_menu();
                                }
                            }
                        }
                    },
                );
                if let Some(pre) = chosen_preset {
                    self.apply_preset(&pre);
                }
            });
        });

        ui.add_space(2.0);
        ui.label(
            RichText::new(format!("Project: {}", self.dataset_group_name()))
                .size(11.5)
                .color(t.text_muted),
        );
        ui.add_space(6.0);

        let tab_bar_w = ui.available_width();
        let half_w = tab_bar_w * 0.5;
        let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(tab_bar_w, 28.0), Sense::hover());

        let classes_rect = Rect::from_min_size(bar_rect.min, Vec2::new(half_w, 28.0));
        let layers_rect = Rect::from_min_size(
            Pos2::new(bar_rect.min.x + half_w, bar_rect.min.y),
            Vec2::new(half_w, 28.0),
        );

        if ui
            .interact(classes_rect, Id::new("lrs_tab_classes"), Sense::click())
            .clicked()
        {
            self.annotation_tab = AnnotationTab::Classes;
        }
        if ui
            .interact(layers_rect, Id::new("lrs_tab_layers"), Sense::click())
            .clicked()
        {
            self.annotation_tab = AnnotationTab::Layers;
        }

        let painter = ui.painter();
        painter.line_segment(
            [
                Pos2::new(bar_rect.left(), bar_rect.bottom()),
                Pos2::new(bar_rect.right(), bar_rect.bottom()),
            ],
            Stroke::new(1.0_f32, t.border),
        );

        let c_title = format!("Classes ({})", self.classes.len());
        let l_title = format!("Layers ({})", cur_boxes.len());
        for (tab, rect, label) in [
            (AnnotationTab::Classes, classes_rect, c_title.as_str()),
            (AnnotationTab::Layers, layers_rect, l_title.as_str()),
        ] {
            let active = self.annotation_tab == tab;
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(12.5),
                if active { t.purple } else { t.text_muted },
            );
            if active {
                painter.line_segment(
                    [
                        Pos2::new(rect.left(), rect.bottom()),
                        Pos2::new(rect.right(), rect.bottom()),
                    ],
                    Stroke::new(2.4_f32, t.purple),
                );
            }
        }

        ui.add_space(6.0);

        match self.annotation_tab {
            AnnotationTab::Classes => self.render_classes_tab(ui, &cur_boxes),
            AnnotationTab::Layers => self.render_layers_tab(ui, &cur_boxes, cur_dims),
        }
    }

    fn render_classes_tab(&mut self, ui: &mut Ui, cur_boxes: &[BBox]) {
        let t = self.theme();
        let selected_box_class = self
            .selected_box
            .and_then(|bi| cur_boxes.get(bi))
            .map(|b| b.class_id);

        let mut counts: HashMap<u32, usize> = HashMap::new();
        for b in cur_boxes {
            *counts.entry(b.class_id).or_insert(0) += 1;
        }

        let show_search = self.classes.len() > 9
            || !self.class_search_query.is_empty()
            || self.focus_class_search_next_frame;

        let mut enter_assign_first_match = false;
        if show_search {
            ui.horizontal(|ui| {
                let has_q = !self.class_search_query.is_empty();
                let w = ui.available_width() - if has_q { 24.0 } else { 0.0 };
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.class_search_query)
                        .hint_text("Quick find class [/] (Enter to pick)...")
                        .desired_width(w),
                );
                if self.focus_class_search_next_frame {
                    resp.request_focus();
                    self.focus_class_search_next_frame = false;
                }
                if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    enter_assign_first_match = true;
                }
                if has_q && ui.small_button("×").clicked() {
                    self.class_search_query.clear();
                }
            });
            ui.add_space(4.0);
        }

        let q = self.class_search_query.trim().to_ascii_lowercase();
        let matching_indices: Vec<usize> = self
            .classes
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                q.is_empty()
                    || c.name.to_ascii_lowercase().contains(&q)
                    || c.id.to_string() == q
            })
            .map(|(idx, _)| idx)
            .collect();

        if enter_assign_first_match {
            if let Some(&first_slot) = matching_indices.first() {
                let cid = self.classes[first_slot].id;
                self.assign_or_select_class(cid);
                self.class_search_query.clear();
            }
        }

        let mut clicked_assign: Option<u32> = None;
        let mut clicked_toggle_vis: Option<usize> = None;

        ScrollArea::vertical()
            .id_salt("lrs_classes_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for &slot_idx in &matching_indices {
                    let cls = &self.classes[slot_idx];
                    let cid = cls.id;
                    let is_active = selected_box_class == Some(cid)
                        || (selected_box_class.is_none() && self.active_class_id == cid);

                    let (row_rect, resp) = ui
                        .allocate_exact_size(Vec2::new(ui.available_width(), 31.0), Sense::click());

                    let bg = if is_active {
                        t.purple_soft
                    } else if resp.hovered() {
                        t.bg_hover
                    } else {
                        t.bg_panel
                    };
                    let stroke = if is_active {
                        Stroke::new(1.0_f32, t.purple_border)
                    } else {
                        Stroke::NONE
                    };

                    let painter = ui.painter();
                    painter.rect(row_rect, Rounding::same(6.0), bg, stroke);

                    let dot_center = Pos2::new(row_rect.left() + 13.0, row_rect.center().y);
                    let dot_color = if cls.visible {
                        cls.color32()
                    } else {
                        t.text_muted
                    };
                    painter.circle_filled(dot_center, 5.5, dot_color);
                    painter.circle_stroke(
                        dot_center,
                        5.5,
                        Stroke::new(1.3_f32, Color32::from_rgb(17, 24, 39)),
                    );

                    let max_chars = 18;
                    let disp_name = truncate_filename(&format!("{}: {}", cls.id, cls.name), max_chars);
                    painter.text(
                        Pos2::new(dot_center.x + 12.0, row_rect.center().y),
                        Align2::LEFT_CENTER,
                        disp_name,
                        FontId::proportional(12.8),
                        if cls.visible {
                            t.text_primary
                        } else {
                            t.text_muted
                        },
                    );

                    if slot_idx < 9 {
                        painter.text(
                            Pos2::new(row_rect.right() - 62.0, row_rect.center().y),
                            Align2::CENTER_CENTER,
                            format!("[{}]", slot_idx + 1),
                            FontId::monospace(10.5),
                            t.text_muted,
                        );
                    }

                    let vis_rect = Rect::from_min_max(
                        Pos2::new(row_rect.right() - 50.0, row_rect.top() + 4.0),
                        Pos2::new(row_rect.right() - 30.0, row_rect.bottom() - 4.0),
                    );
                    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
                    let vis_hovered = pointer_pos.map(|p| vis_rect.contains(p)).unwrap_or(false);
                    if vis_hovered || !cls.visible {
                        draw_eye_icon(
                            painter,
                            vis_rect.center(),
                            cls.visible,
                            if vis_hovered { t.purple } else { t.text_muted },
                        );
                    }

                    let count = counts.get(&cid).copied().unwrap_or(0);
                    let count_rect = Rect::from_min_max(
                        Pos2::new(row_rect.right() - 28.0, row_rect.top() + 6.0),
                        Pos2::new(row_rect.right() - 4.0, row_rect.bottom() - 6.0),
                    );
                    painter.rect_filled(count_rect, Rounding::same(8.0), t.bg_pill);
                    painter.text(
                        count_rect.center(),
                        Align2::CENTER_CENTER,
                        format!("{count}"),
                        FontId::proportional(10.5),
                        t.text_muted,
                    );

                    if resp.clicked() {
                        if vis_hovered {
                            clicked_toggle_vis = Some(slot_idx);
                        } else {
                            clicked_assign = Some(cid);
                        }
                    }
                    ui.add_space(2.0);
                }
            });

        if let Some(slot) = clicked_toggle_vis {
            self.classes[slot].visible = !self.classes[slot].visible;
            self.trigger_auto_save();
        }
        if let Some(cid) = clicked_assign {
            self.assign_or_select_class(cid);
        }
    }

    fn render_layers_tab(&mut self, ui: &mut Ui, cur_boxes: &[BBox], dims: Option<(u32, u32)>) {
        let t = self.theme();
        if cur_boxes.is_empty() {
            ui.add_space(10.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new("0 boxes in this frame.\nDrag on canvas or press [W] to draw.")
                        .size(12.0)
                        .color(t.text_muted),
                );
                let can_copy_prev = self
                    .current_idx
                    .map(|idx| idx > 0 && !self.entries[idx - 1].boxes.is_empty())
                    .unwrap_or(false);
                if can_copy_prev {
                    ui.add_space(6.0);
                    if ui
                        .button(
                            RichText::new("Copy Boxes from Previous Frame [B]")
                                .size(11.5)
                                .color(t.purple),
                        )
                        .clicked()
                    {
                        self.copy_boxes_from_previous_frame();
                    }
                }
            });
            return;
        }

        let mut select_req: Option<usize> = None;
        let mut delete_req: Option<usize> = None;
        let mut hover_req: Option<usize> = None;

        ScrollArea::vertical()
            .id_salt("lrs_layers_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (b_idx, bbox) in cur_boxes.iter().enumerate() {
                    let is_sel = self.selected_box == Some(b_idx);
                    let (row_rect, resp) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), 28.0),
                        Sense::click(),
                    );
                    if resp.hovered() {
                        hover_req = Some(b_idx);
                    }

                    let bg = if is_sel {
                        t.purple_soft
                    } else if resp.hovered() {
                        t.bg_hover
                    } else {
                        t.bg_panel
                    };
                    let stroke = if is_sel {
                        Stroke::new(1.0_f32, t.purple_border)
                    } else {
                        Stroke::NONE
                    };
                    let painter = ui.painter();
                    painter.rect(row_rect, Rounding::same(5.0), bg, stroke);

                    let dot_center = Pos2::new(row_rect.left() + 12.0, row_rect.center().y);
                    painter.circle_filled(dot_center, 4.5, self.class_color(bbox.class_id));
                    painter.circle_stroke(
                        dot_center,
                        4.5,
                        Stroke::new(1.2_f32, Color32::from_rgb(17, 24, 39)),
                    );

                    painter.text(
                        Pos2::new(dot_center.x + 11.0, row_rect.center().y),
                        Align2::LEFT_CENTER,
                        format!("#{}  {}", b_idx + 1, self.class_name(bbox.class_id)),
                        FontId::proportional(12.2),
                        t.text_primary,
                    );

                    let del_rect = Rect::from_min_max(
                        Pos2::new(row_rect.right() - 24.0, row_rect.top() + 3.0),
                        Pos2::new(row_rect.right() - 4.0, row_rect.bottom() - 3.0),
                    );
                    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
                    let del_hovered = pointer_pos.map(|p| del_rect.contains(p)).unwrap_or(false);
                    if del_hovered {
                        painter.rect_filled(del_rect, Rounding::same(4.0), t.red_hover_bg);
                    }
                    painter.text(
                        del_rect.center(),
                        Align2::CENTER_CENTER,
                        "×",
                        FontId::proportional(14.0),
                        if del_hovered { t.red_fg } else { t.text_muted },
                    );

                    let dim_txt = if let Some(d) = dims {
                        let (pw, ph) = bbox.pixel_size(d);
                        format!("{pw}×{ph}")
                    } else {
                        format!("{:.2}×{:.2}", bbox.width, bbox.height)
                    };
                    painter.text(
                        Pos2::new(del_rect.left() - 6.0, row_rect.center().y),
                        Align2::RIGHT_CENTER,
                        dim_txt,
                        FontId::monospace(10.5),
                        t.text_muted,
                    );

                    if resp.clicked() {
                        if del_hovered {
                            delete_req = Some(b_idx);
                        } else {
                            select_req = Some(b_idx);
                        }
                    }
                    ui.add_space(2.0);
                }
            });

        if hover_req.is_some() {
            self.hovered_box = hover_req;
        }
        if let Some(idx) = select_req {
            self.selected_box = Some(idx);
        }
        if let Some(idx) = delete_req {
            self.delete_box_at(idx);
        }
    }

    fn render_frames_section(&mut self, ui: &mut Ui) {
        let t = self.theme();
        let total = self.entries.len();
        let reviewed = self.entries.iter().filter(|e| e.status.is_reviewed()).count();
        let unreviewed = total.saturating_sub(reviewed);

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Frames")
                    .strong()
                    .size(14.5)
                    .color(t.text_primary),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{reviewed}/{total} OK"))
                        .strong()
                        .size(11.5)
                        .color(t.green_fg),
                );
            });
        });

        let progress = if total > 0 {
            reviewed as f32 / total as f32
        } else {
            0.0
        };
        ui.add_space(4.0);
        ui.add(
            egui::ProgressBar::new(progress)
                .desired_height(5.0)
                .fill(t.green_solid),
        );
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            for (mode, label) in [
                (SidebarFilter::All, format!("All ({total})")),
                (SidebarFilter::Unreviewed, format!("Todo ({unreviewed})")),
                (SidebarFilter::Reviewed, format!("OK ({reviewed})")),
            ] {
                let active = self.sidebar_filter == mode;
                let btn = egui::Button::new(
                    RichText::new(label)
                        .size(11.0)
                        .color(if active { t.purple } else { t.text_muted }),
                )
                .fill(if active { t.purple_soft } else { t.bg_pill })
                .rounding(Rounding::same(12.0));
                if ui.add(btn).clicked() {
                    self.sidebar_filter = mode;
                }
            }
        });

        ui.add_space(5.0);
        ui.horizontal(|ui| {
            let has_query = !self.frame_search_query.is_empty();
            let text_w = ui.available_width() - if has_query { 24.0 } else { 0.0 };
            ui.add(
                egui::TextEdit::singleline(&mut self.frame_search_query)
                    .hint_text("Search frames...")
                    .desired_width(text_w),
            );
            if has_query && ui.small_button("×").clicked() {
                self.frame_search_query.clear();
            }
        });

        ui.add_space(5.0);

        let visible_indices = self.filtered_frame_indices();
        if visible_indices.is_empty() {
            ui.add_space(16.0);
            ui.vertical_centered(|ui| {
                let msg = if self.entries.is_empty() {
                    "No frames loaded yet."
                } else {
                    "No frames match filter."
                };
                ui.label(RichText::new(msg).size(12.0).color(t.text_muted));
            });
            return;
        }

        let row_height = 31.0;
        let mut scroll_area = ScrollArea::vertical()
            .id_salt("lrs_frames_scroll")
            .auto_shrink([false, false]);
        if self.scroll_to_current {
            if let Some(cur) = self.current_idx {
                if let Some(pos_in_vis) = visible_indices.iter().position(|&i| i == cur) {
                    let target_y = (pos_in_vis as f32 * (row_height + 3.0) - 90.0).max(0.0);
                    scroll_area = scroll_area.vertical_scroll_offset(target_y);
                }
            }
            self.scroll_to_current = false;
        }

        let mut clicked_idx: Option<usize> = None;

        scroll_area.show_rows(ui, row_height, visible_indices.len(), |ui, row_range| {
            for vis_row in row_range {
                let entry_idx = visible_indices[vis_row];
                let entry = &self.entries[entry_idx];
                let is_active = self.current_idx == Some(entry_idx);

                let (row_rect, resp) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width(), row_height - 2.0),
                    Sense::click(),
                );

                let bg = if is_active {
                    t.purple_soft
                } else if resp.hovered() {
                    t.bg_hover
                } else {
                    t.bg_panel
                };
                let stroke = if is_active {
                    Stroke::new(1.0_f32, t.purple_border)
                } else {
                    Stroke::NONE
                };

                let painter = ui.painter();
                painter.rect(row_rect, Rounding::same(6.0), bg, stroke);

                let (badge_txt, badge_bg, badge_fg, badge_w) = match entry.status {
                    ReviewStatus::Reviewed => ("OK", t.green_bg, t.green_fg, 30.0),
                    ReviewStatus::Unreviewed => ("Todo", t.amber_bg, t.amber_fg, 38.0),
                };
                let badge_rect = Rect::from_min_max(
                    Pos2::new(row_rect.right() - badge_w - 4.0, row_rect.top() + 5.5),
                    Pos2::new(row_rect.right() - 4.0, row_rect.bottom() - 5.5),
                );
                painter.rect_filled(badge_rect, Rounding::same(8.0), badge_bg);
                painter.text(
                    badge_rect.center(),
                    Align2::CENTER_CENTER,
                    badge_txt,
                    FontId::proportional(10.0),
                    badge_fg,
                );

                let count_rect = Rect::from_min_max(
                    Pos2::new(badge_rect.left() - 28.0, row_rect.top() + 5.5),
                    Pos2::new(badge_rect.left() - 4.0, row_rect.bottom() - 5.5),
                );
                painter.rect_filled(count_rect, Rounding::same(8.0), t.bg_pill);
                painter.text(
                    count_rect.center(),
                    Align2::CENTER_CENTER,
                    format!("{}", entry.boxes.len()),
                    FontId::proportional(10.5),
                    t.text_muted,
                );

                let max_name_w = (count_rect.left() - row_rect.left() - 12.0).max(40.0);
                let display_name = truncate_filename(&entry.file_name, (max_name_w / 6.8) as usize);
                painter.text(
                    Pos2::new(row_rect.left() + 8.0, row_rect.center().y),
                    Align2::LEFT_CENTER,
                    display_name,
                    FontId::proportional(11.8),
                    if is_active { t.purple } else { t.text_primary },
                );

                if resp.clicked() {
                    clicked_idx = Some(entry_idx);
                }
            }
        });

        if let Some(idx) = clicked_idx {
            self.scroll_to_current = false;
            self.select_image_index(idx);
        }
    }

    fn render_right_tool_rail(&mut self, ctx: &Context) {
        let t = self.theme();

        egui::SidePanel::right("lrs_tool_rail")
            .exact_width(54.0)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(t.bg_panel)
                    .inner_margin(Margin::symmetric(7.0, 8.0))
                    .stroke(Stroke::new(1.0_f32, t.border)),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    if tool_rail_button(
                        ui,
                        &t,
                        self.active_tool == ActiveTool::Select,
                        true,
                        "Select / Edit Box [V]",
                        |painter, rect, fg| draw_cursor_icon(painter, rect, fg),
                    ) {
                        self.active_tool = ActiveTool::Select;
                    }
                    ui.add_space(4.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        self.active_tool == ActiveTool::Draw,
                        true,
                        "Draw Bounding Box [W]",
                        |painter, rect, fg| draw_bbox_icon(painter, rect, fg),
                    ) {
                        self.active_tool = if self.active_tool == ActiveTool::Draw {
                            ActiveTool::Select
                        } else {
                            self.selected_box = None;
                            ActiveTool::Draw
                        };
                    }
                    ui.add_space(4.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        self.active_tool == ActiveTool::Pan,
                        !self.entries.is_empty(),
                        "Pan / Hand Tool [P] (1-finger drag on touchpad)",
                        |painter, rect, fg| draw_pan_arrows_icon(painter, rect, fg),
                    ) {
                        self.active_tool = if self.active_tool == ActiveTool::Pan {
                            ActiveTool::Select
                        } else {
                            ActiveTool::Pan
                        };
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        false,
                        !self.entries.is_empty(),
                        "Zoom In (Pinch Out / Ctrl+Wheel)",
                        |painter, rect, fg| draw_plus_icon(painter, rect, fg),
                    ) {
                        self.zoom = (self.zoom * 1.25).clamp(0.15, 40.0);
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        false,
                        !self.entries.is_empty(),
                        "Zoom Out (Pinch In / Ctrl+Wheel)",
                        |painter, rect, fg| draw_minus_icon(painter, rect, fg),
                    ) {
                        self.zoom = (self.zoom / 1.25).clamp(0.15, 40.0);
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        false,
                        !self.entries.is_empty(),
                        "Fit Frame [F]",
                        |painter, rect, fg| draw_fit_icon(painter, rect, fg),
                    ) {
                        self.zoom = 1.0;
                        self.pan = Vec2::ZERO;
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        self.lock_zoom,
                        true,
                        "Lock Zoom & Pan across frames",
                        |painter, rect, fg| draw_lock_icon(painter, rect, fg),
                    ) {
                        self.lock_zoom = !self.lock_zoom;
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        self.boxes_temporarily_hidden(),
                        !self.entries.is_empty(),
                        "Hide / Show All Boxes to Inspect Raw Image (or Hold [Tab])",
                        |painter, rect, fg| {
                            draw_eye_icon(
                                painter,
                                rect.center(),
                                !self.boxes_temporarily_hidden(),
                                fg,
                            )
                        },
                    ) {
                        self.hide_all_boxes_toggle = !self.hide_all_boxes_toggle;
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        self.config.show_all_labels,
                        true,
                        "Show Labels on All Boxes [L]",
                        |painter, rect, fg| draw_label_icon(painter, rect, fg),
                    ) {
                        self.config.show_all_labels = !self.config.show_all_labels;
                        let _ = self.config.save();
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        self.config.focus_dim,
                        true,
                        "Spotlight Focus on Selected Box [H]",
                        |painter, rect, fg| draw_spotlight_icon(painter, rect, fg),
                    ) {
                        self.config.focus_dim = !self.config.focus_dim;
                        let _ = self.config.save();
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    let (can_undo, can_redo) = self
                        .current_idx
                        .and_then(|i| self.entries.get(i))
                        .map(|e| (!e.undo_stack.is_empty(), !e.redo_stack.is_empty()))
                        .unwrap_or((false, false));

                    if tool_rail_button(
                        ui,
                        &t,
                        false,
                        can_undo,
                        "Undo [Ctrl+Z]",
                        |painter, rect, fg| draw_undo_icon(painter, rect, fg),
                    ) {
                        self.undo_current_image();
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        false,
                        can_redo,
                        "Redo [Ctrl+Y / Ctrl+Shift+Z]",
                        |painter, rect, fg| draw_redo_icon(painter, rect, fg),
                    ) {
                        self.redo_current_image();
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        false,
                        self.selected_box.is_some(),
                        "Confirm Box & Deselect [Enter]",
                        |painter, rect, fg| {
                            let c = if self.selected_box.is_some() {
                                t.green_fg
                            } else {
                                fg
                            };
                            draw_check_icon(painter, rect, c);
                        },
                    ) {
                        self.confirm_and_deselect_box();
                    }
                    ui.add_space(3.0);

                    if tool_rail_button(
                        ui,
                        &t,
                        false,
                        self.selected_box.is_some(),
                        "Delete Selected Box [Delete / Backspace]",
                        |painter, rect, fg| {
                            let c = if self.selected_box.is_some() {
                                t.red_fg
                            } else {
                                fg
                            };
                            draw_trash_icon(painter, rect, c);
                        },
                    ) {
                        self.delete_selected_box();
                    }
                });
            });
    }

    fn render_class_manager_modal(&mut self, ctx: &Context) {
        if !self.show_class_manager {
            return;
        }
        let t = self.theme();

        let screen = ctx.screen_rect();
        egui::Area::new(Id::new("lrs_cls_mgr_backdrop"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(rect, Rounding::ZERO, Color32::from_black_alpha(115));
            });

        let mut open = self.show_class_manager;
        let mut preset_to_apply: Option<ClassPreset> = None;
        let mut custom_preset_to_delete: Option<String> = None;
        let mut save_preset_clicked = false;
        let mut import_yaml_clicked = false;
        let mut compact_ids_clicked = false;
        let mut add_class_clicked = false;
        let mut swap_id_req: Option<(u32, u32)> = None;
        let mut delete_id_req: Option<u32> = None;
        let mut any_inline_modified = false;

        let win_resp = egui::Window::new("Dynamic Class Manager & Presets")
            .collapsible(false)
            .resizable(true)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .default_size(Vec2::new(560.0, 520.0))
            .frame(
                egui::Frame::window(&ctx.style())
                    .fill(t.bg_panel)
                    .rounding(Rounding::same(10.0))
                    .stroke(Stroke::new(1.0_f32, t.border))
                    .inner_margin(Margin::same(16.0)),
            )
            .open(&mut open)
            .show(ctx, |ui| {

                ui.label(
                    RichText::new("1-Click Class Presets")
                        .strong()
                        .size(13.0)
                        .color(t.text_primary),
                );
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    for pre in &self.builtin_presets {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(&pre.name).size(11.8).color(t.purple),
                                )
                                .fill(t.purple_soft)
                                .stroke(Stroke::new(1.0_f32, t.purple_border))
                                .rounding(Rounding::same(6.0)),
                            )
                            .clicked()
                        {
                            preset_to_apply = Some(pre.clone());
                        }
                    }
                    for pre in &self.config.custom_presets {
                        ui.horizontal(|ui| {
                            if ui
                                .button(format!("{} ({})", pre.name, pre.classes.len()))
                                .clicked()
                            {
                                preset_to_apply = Some(pre.clone());
                            }
                            if ui
                                .small_button("×")
                                .on_hover_text("Delete saved preset")
                                .clicked()
                            {
                                custom_preset_to_delete = Some(pre.name.clone());
                            }
                        });
                    }
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_preset_name)
                            .hint_text("Save current schema as preset...")
                            .desired_width(220.0),
                    );
                    if ui.button("Save Preset").clicked() {
                        save_preset_clicked = true;
                    }
                    ui.separator();
                    if ui.button("Import data.yaml...").clicked() {
                        import_yaml_clicked = true;
                    }
                    if ui
                        .button("Compact IDs (0..N-1)")
                        .on_hover_text(
                            "Re-index class IDs sequentially 0, 1, 2... and update all boxes",
                        )
                        .clicked()
                    {
                        compact_ids_clicked = true;
                    }
                });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(8.0);

                ui.horizontal(|ui| {
                    ui.color_edit_button_srgb(&mut self.new_class_color);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.new_class_name)
                            .hint_text("New class name (e.g. referee, truck, ball)...")
                            .desired_width(280.0),
                    );
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        add_class_clicked = true;
                    }
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("+ Add Class")
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(t.purple)
                            .rounding(Rounding::same(6.0)),
                        )
                        .clicked()
                    {
                        add_class_clicked = true;
                    }
                });

                ui.add_space(8.0);

                let len = self.classes.len();
                let ids_snapshot: Vec<u32> = self.classes.iter().map(|c| c.id).collect();

                ScrollArea::vertical()
                    .id_salt("lrs_cls_mgr_table")
                    .max_height(280.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for idx in 0..len {
                            let cur_id = self.classes[idx].id;
                            let mut edited_id = cur_id;

                            ui.horizontal(|ui| {
                                if ui
                                    .color_edit_button_srgb(&mut self.classes[idx].color)
                                    .changed()
                                {
                                    any_inline_modified = true;
                                }

                                ui.label(RichText::new("ID:").size(11.5).color(t.text_muted));
                                let id_resp = ui.add(
                                    egui::DragValue::new(&mut edited_id)
                                        .range(0..=999)
                                        .speed(0.2),
                                );
                                if id_resp.changed() && edited_id != cur_id {
                                    swap_id_req = Some((cur_id, edited_id));
                                }

                                if ui
                                    .add_enabled(idx > 0, egui::Button::new("Up").small())
                                    .on_hover_text("Swap ID with class above")
                                    .clicked()
                                {
                                    swap_id_req = Some((cur_id, ids_snapshot[idx - 1]));
                                }
                                if ui
                                    .add_enabled(idx + 1 < len, egui::Button::new("Dn").small())
                                    .on_hover_text("Swap ID with class below")
                                    .clicked()
                                {
                                    swap_id_req = Some((cur_id, ids_snapshot[idx + 1]));
                                }

                                if ui
                                    .add(
                                        egui::TextEdit::singleline(&mut self.classes[idx].name)
                                            .desired_width(195.0),
                                    )
                                    .changed()
                                {
                                    any_inline_modified = true;
                                }

                                if idx < 9 {
                                    ui.label(
                                        RichText::new(format!("[{}]", idx + 1))
                                            .monospace()
                                            .size(11.0)
                                            .color(t.text_muted),
                                    );
                                } else {
                                    ui.add_space(22.0);
                                }

                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Delete").size(11.0).color(t.red_fg),
                                        )
                                        .fill(t.bg_pill),
                                    )
                                    .clicked()
                                {
                                    delete_id_req = Some(cur_id);
                                }
                            });
                            ui.add_space(2.0);
                        }
                    });

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(
                            "Tip: Changing or swapping class IDs automatically updates all boxes across all frames.",
                        )
                        .size(11.0)
                        .color(t.text_muted),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Done").strong().color(Color32::WHITE),
                                )
                                .fill(t.green_solid)
                                .min_size(Vec2::new(80.0, 30.0)),
                            )
                            .clicked()
                        {
                            self.show_class_manager = false;
                        }
                    });
                });
            });

        if let Some(ir) = win_resp {
            ctx.move_to_top(ir.response.layer_id);
        }

        if !open {
            self.show_class_manager = false;
        }

        if let Some(pre) = preset_to_apply {
            self.apply_preset(&pre);
        }
        if let Some(del_name) = custom_preset_to_delete {
            self.config
                .custom_presets
                .retain(|p| p.name != del_name);
            let _ = self.config.save();
        }
        if save_preset_clicked {
            self.save_current_classes_as_custom_preset();
        }
        if import_yaml_clicked {
            self.import_classes_from_yaml_dialog();
        }
        if compact_ids_clicked {
            if compact_class_ids_sequential(&mut self.classes, &mut self.entries) {
                self.ensure_valid_active_class();
                self.trigger_auto_save();
                self.set_banner(
                    StatusBannerKind::Success,
                    "Compacted class IDs sequentially (0..N-1) and updated all boxes.",
                );
            }
        }
        if add_class_clicked {
            self.add_new_class();
        }
        if let Some((old_id, new_id)) = swap_id_req {
            if change_or_swap_class_id(&mut self.classes, &mut self.entries, old_id, new_id) {
                if self.active_class_id == old_id {
                    self.active_class_id = new_id;
                }
                self.trigger_auto_save();
            }
        }
        if let Some(del_id) = delete_id_req {
            self.delete_class_by_id(del_id);
        }
        if any_inline_modified {
            self.trigger_auto_save();
        }
    }

    fn render_center_canvas(&mut self, ctx: &Context) {
        let t = self.theme();

        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(t.bg_canvas)
                    .inner_margin(Margin::same(0.0)),
            )
            .show(ctx, |ui| {
                let full_rect = ui.available_rect_before_wrap();

                if self.entries.is_empty() {
                    self.render_welcome_and_recent_projects(ui, full_rect);
                    return;
                }

                let Some(cur_idx) = self.current_idx else {
                    return;
                };

                let image_path = self.entries[cur_idx].image_path.clone();
                let file_name = self.entries[cur_idx].file_name.clone();

                if let Some(err_msg) = self.textures.get_error(&image_path) {
                    ui.painter_at(full_rect).text(
                        full_rect.center(),
                        Align2::CENTER_CENTER,
                        err_msg,
                        FontId::proportional(14.0),
                        t.red_fg,
                    );
                    return;
                }

                let Some((tex_id, dims)) =
                    self.textures.get(&image_path).map(|(h, d)| (h.id(), d))
                else {
                    self.schedule_prefetch(cur_idx);
                    ui.painter_at(full_rect).text(
                        full_rect.center(),
                        Align2::CENTER_CENTER,
                        format!("Loading {file_name}..."),
                        FontId::proportional(14.0),
                        t.text_muted,
                    );
                    return;
                };

                if self.entries[cur_idx].dimensions.is_none() {
                    self.entries[cur_idx].dimensions = Some(dims);
                }

                let show_scrollbars = self.zoom > 1.01;
                let canvas_rect = if show_scrollbars {
                    Rect::from_min_max(
                        full_rect.min,
                        Pos2::new(
                            (full_rect.right() - SCROLLBAR_THICKNESS).max(full_rect.left() + 64.0),
                            (full_rect.bottom() - SCROLLBAR_THICKNESS).max(full_rect.top() + 64.0),
                        ),
                    )
                } else {
                    full_rect
                };

                let response = ui.allocate_rect(full_rect, Sense::click_and_drag());
                let pointer_pos =
                    ctx.input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()));

                let avail_w = (canvas_rect.width() - 40.0).max(32.0);
                let avail_h = (canvas_rect.height() - 40.0).max(32.0);
                let fit_scale = (avail_w / dims.0 as f32)
                    .min(avail_h / dims.1 as f32)
                    .max(0.005);

                let space_held =
                    !ctx.wants_keyboard_input() && ctx.input(|i| i.key_down(Key::Space));

                if response.hovered() && !self.any_modal_open() {
                    let (scroll_delta, zoom_delta, ctrl_held, shift_held) = ctx.input(|i| {
                        (
                            i.smooth_scroll_delta,
                            i.zoom_delta(),
                            i.modifiers.ctrl || i.modifiers.command,
                            i.modifiers.shift,
                        )
                    });

                    if (zoom_delta - 1.0).abs() > 0.001 {
                        self.apply_cursor_zoom(canvas_rect, pointer_pos, zoom_delta);
                    } else if ctrl_held && scroll_delta.y.abs() > 0.01 {
                        let factor = (scroll_delta.y * 0.0022).exp();
                        self.apply_cursor_zoom(canvas_rect, pointer_pos, factor);
                    } else if scroll_delta.x.abs() > 0.01 || scroll_delta.y.abs() > 0.01 {
                        if self.config.touchpad_pan {
                            self.pan += scroll_delta;
                        } else if shift_held || scroll_delta.x.abs() > scroll_delta.y.abs() {
                            let dx = if scroll_delta.x.abs() > 0.01 {
                                scroll_delta.x
                            } else {
                                scroll_delta.y
                            };
                            self.pan.x += dx;
                        } else {
                            let factor = (scroll_delta.y * 0.0018).exp();
                            self.apply_cursor_zoom(canvas_rect, pointer_pos, factor);
                        }
                    }
                }

                let actual_scale = fit_scale * self.zoom;
                let img_screen_size =
                    Vec2::new(dims.0 as f32 * actual_scale, dims.1 as f32 * actual_scale);
                let pad = 48.0;
                let total_virtual_w = (img_screen_size.x + pad * 2.0).max(canvas_rect.width());
                let total_virtual_h = (img_screen_size.y + pad * 2.0).max(canvas_rect.height());
                let max_pan_x = ((total_virtual_w - canvas_rect.width()) * 0.5).max(0.0);
                let max_pan_y = ((total_virtual_h - canvas_rect.height()) * 0.5).max(0.0);

                let scrollbar_consumed = if show_scrollbars && !self.any_modal_open() {
                    self.process_and_paint_scrollbars(
                        ctx,
                        ui,
                        full_rect,
                        canvas_rect,
                        total_virtual_w,
                        total_virtual_h,
                        max_pan_x,
                        max_pan_y,
                        pointer_pos,
                    )
                } else {
                    if matches!(
                        self.interaction,
                        CanvasInteraction::ScrollingH { .. } | CanvasInteraction::ScrollingV { .. }
                    ) {
                        self.interaction = CanvasInteraction::None;
                    }
                    false
                };

                self.pan.x = self.pan.x.clamp(-max_pan_x, max_pan_x);
                self.pan.y = self.pan.y.clamp(-max_pan_y, max_pan_y);

                let middle_down = ctx.input(|i| i.pointer.button_down(PointerButton::Middle));
                let secondary_down = ctx.input(|i| i.pointer.button_down(PointerButton::Secondary));
                let primary_down = ctx.input(|i| i.pointer.button_down(PointerButton::Primary));
                let pan_tool_active = self.active_tool == ActiveTool::Pan;

                let is_panning = !scrollbar_consumed
                    && !self.any_modal_open()
                    && response.hovered()
                    && (middle_down
                        || secondary_down
                        || ((space_held || pan_tool_active) && primary_down));

                if is_panning {
                    let delta = ctx.input(|i| i.pointer.delta());
                    self.pan = (self.pan + delta)
                        .clamp(Vec2::new(-max_pan_x, -max_pan_y), Vec2::new(max_pan_x, max_pan_y));
                    ctx.set_cursor_icon(CursorIcon::Grabbing);
                } else if (space_held || pan_tool_active)
                    && response.hovered()
                    && !scrollbar_consumed
                {
                    ctx.set_cursor_icon(CursorIcon::Grab);
                }

                if response.double_clicked_by(PointerButton::Middle) {
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                }

                let image_rect =
                    Rect::from_center_size(canvas_rect.center() + self.pan, img_screen_size);
                let painter = ui.painter_at(canvas_rect);

                painter.rect_filled(
                    image_rect.translate(Vec2::new(0.0, 2.0)).expand(2.0),
                    Rounding::same(2.0),
                    Color32::from_black_alpha(22),
                );
                painter.image(
                    tex_id,
                    image_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                let hud_consumed =
                    self.process_bottom_hud_clicks(ctx, canvas_rect, pointer_pos, scrollbar_consumed);

                let peeking_raw = self.boxes_temporarily_hidden();

                let confirm_bar_rect = if peeking_raw {
                    None
                } else {
                    self.compute_floating_confirm_bar_rect(cur_idx, canvas_rect, image_rect)
                };
                let confirm_bar_consumed = if let Some(bar_rect) = confirm_bar_rect {
                    self.process_floating_confirm_bar_clicks(
                        ctx,
                        bar_rect,
                        pointer_pos,
                        scrollbar_consumed || hud_consumed,
                    )
                } else {
                    false
                };

                let pointer_blocked = scrollbar_consumed
                    || hud_consumed
                    || confirm_bar_consumed
                    || space_held
                    || pan_tool_active
                    || middle_down
                    || secondary_down
                    || peeking_raw
                    || self.any_modal_open();

                if !pointer_blocked {
                    self.process_canvas_box_interactions(
                        ctx,
                        cur_idx,
                        canvas_rect,
                        image_rect,
                        pointer_pos,
                    );
                }

                if peeking_raw {

                    let badge_txt = if self.tab_peek_active {
                        "RAW IMAGE PEEK (Release Tab to show boxes)"
                    } else {
                        "BOXES HIDDEN (Click Eye on right toolbar to show)"
                    };
                    let galley =
                        painter.layout_no_wrap(badge_txt.into(), FontId::proportional(12.0), Color32::WHITE);
                    let pill = Rect::from_min_size(
                        canvas_rect.left_top() + Vec2::new(12.0, 12.0),
                        galley.size() + Vec2::new(16.0, 8.0),
                    );
                    painter.rect_filled(pill, Rounding::same(8.0), t.purple);
                    painter.galley(pill.left_top() + Vec2::new(8.0, 4.0), galley, Color32::WHITE);
                } else {
                    self.paint_roboflow_boxes(&painter, cur_idx, canvas_rect, image_rect);

                    if let Some(bar_rect) =
                        self.compute_floating_confirm_bar_rect(cur_idx, canvas_rect, image_rect)
                    {
                        self.paint_floating_confirm_bar(&painter, cur_idx, bar_rect, pointer_pos);
                    }

                    self.paint_draw_overlay(
                        &painter,
                        canvas_rect,
                        image_rect,
                        dims,
                        pointer_pos,
                        space_held || pan_tool_active,
                    );
                }

                self.paint_bottom_hud_visuals(&painter, canvas_rect, dims, pointer_pos);
            });
    }

    fn apply_cursor_zoom(&mut self, canvas_rect: Rect, pointer_pos: Option<Pos2>, factor: f32) {
        let old_zoom = self.zoom;
        let new_zoom = (old_zoom * factor).clamp(0.15, 40.0);
        let ratio = new_zoom / old_zoom;
        if let Some(cursor) = pointer_pos {
            let old_center = canvas_rect.center() + self.pan;
            let rel = cursor - old_center;
            let new_center = cursor - rel * ratio;
            self.pan = new_center - canvas_rect.center();
        }
        self.zoom = new_zoom;
    }

    #[allow(clippy::too_many_arguments)]
    fn process_and_paint_scrollbars(
        &mut self,
        ctx: &Context,
        ui: &mut Ui,
        full_rect: Rect,
        canvas_rect: Rect,
        total_virtual_w: f32,
        total_virtual_h: f32,
        max_pan_x: f32,
        max_pan_y: f32,
        pointer_pos: Option<Pos2>,
    ) -> bool {
        let t = self.theme();
        let primary_pressed = ctx.input(|i| i.pointer.button_pressed(PointerButton::Primary));
        let primary_down = ctx.input(|i| i.pointer.button_down(PointerButton::Primary));

        let h_track = Rect::from_min_max(
            Pos2::new(full_rect.left(), canvas_rect.bottom()),
            Pos2::new(canvas_rect.right(), full_rect.bottom()),
        );
        let v_track = Rect::from_min_max(
            Pos2::new(canvas_rect.right(), full_rect.top()),
            Pos2::new(full_rect.right(), canvas_rect.bottom()),
        );
        let corner_rect = Rect::from_min_max(canvas_rect.right_bottom(), full_rect.right_bottom());

        let h_track_len = h_track.width().max(1.0);
        let h_thumb_len =
            ((canvas_rect.width() / total_virtual_w) * h_track_len).clamp(28.0, h_track_len);
        let h_travel = (h_track_len - h_thumb_len).max(1.0);
        let t_x = if max_pan_x > 0.5 {
            (0.5 - self.pan.x / (2.0 * max_pan_x)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let h_thumb = Rect::from_min_size(
            Pos2::new(h_track.left() + t_x * h_travel, h_track.top() + 2.0),
            Vec2::new(h_thumb_len, SCROLLBAR_THICKNESS - 4.0),
        );

        let v_track_len = v_track.height().max(1.0);
        let v_thumb_len =
            ((canvas_rect.height() / total_virtual_h) * v_track_len).clamp(28.0, v_track_len);
        let v_travel = (v_track_len - v_thumb_len).max(1.0);
        let t_y = if max_pan_y > 0.5 {
            (0.5 - self.pan.y / (2.0 * max_pan_y)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let v_thumb = Rect::from_min_size(
            Pos2::new(v_track.left() + 2.0, v_track.top() + t_y * v_travel),
            Vec2::new(SCROLLBAR_THICKNESS - 4.0, v_thumb_len),
        );

        let mut consumed = false;

        match self.interaction {
            CanvasInteraction::ScrollingH { grab_offset_px } => {
                if primary_down {
                    if let Some(pos) = pointer_pos {
                        let new_left = pos.x - grab_offset_px;
                        let new_tx = ((new_left - h_track.left()) / h_travel).clamp(0.0, 1.0);
                        self.pan.x = (0.5 - new_tx) * 2.0 * max_pan_x;
                    }
                    consumed = true;
                } else {
                    self.interaction = CanvasInteraction::None;
                }
            }
            CanvasInteraction::ScrollingV { grab_offset_px } => {
                if primary_down {
                    if let Some(pos) = pointer_pos {
                        let new_top = pos.y - grab_offset_px;
                        let new_ty = ((new_top - v_track.top()) / v_travel).clamp(0.0, 1.0);
                        self.pan.y = (0.5 - new_ty) * 2.0 * max_pan_y;
                    }
                    consumed = true;
                } else {
                    self.interaction = CanvasInteraction::None;
                }
            }
            _ => {
                if let Some(pos) = pointer_pos {
                    if h_track.contains(pos) {
                        consumed = true;
                        ctx.set_cursor_icon(CursorIcon::Default);
                        if primary_pressed && max_pan_x > 0.5 {
                            let grab = if h_thumb.contains(pos) {
                                pos.x - h_thumb.left()
                            } else {
                                let new_tx = ((pos.x - h_thumb_len * 0.5 - h_track.left())
                                    / h_travel)
                                    .clamp(0.0, 1.0);
                                self.pan.x = (0.5 - new_tx) * 2.0 * max_pan_x;
                                h_thumb_len * 0.5
                            };
                            self.interaction = CanvasInteraction::ScrollingH {
                                grab_offset_px: grab,
                            };
                        }
                    } else if v_track.contains(pos) {
                        consumed = true;
                        ctx.set_cursor_icon(CursorIcon::Default);
                        if primary_pressed && max_pan_y > 0.5 {
                            let grab = if v_thumb.contains(pos) {
                                pos.y - v_thumb.top()
                            } else {
                                let new_ty = ((pos.y - v_thumb_len * 0.5 - v_track.top())
                                    / v_travel)
                                    .clamp(0.0, 1.0);
                                self.pan.y = (0.5 - new_ty) * 2.0 * max_pan_y;
                                v_thumb_len * 0.5
                            };
                            self.interaction = CanvasInteraction::ScrollingV {
                                grab_offset_px: grab,
                            };
                        }
                    } else if corner_rect.contains(pos) {
                        consumed = true;
                    }
                }
            }
        }

        let p = ui.painter_at(full_rect);
        p.rect_filled(h_track, Rounding::ZERO, t.scrollbar_track);
        p.rect_filled(v_track, Rounding::ZERO, t.scrollbar_track);
        p.rect_filled(corner_rect, Rounding::ZERO, t.scrollbar_track);

        let h_active = matches!(self.interaction, CanvasInteraction::ScrollingH { .. })
            || pointer_pos.map(|pt| h_thumb.contains(pt)).unwrap_or(false);
        let v_active = matches!(self.interaction, CanvasInteraction::ScrollingV { .. })
            || pointer_pos.map(|pt| v_thumb.contains(pt)).unwrap_or(false);

        p.rect_filled(
            h_thumb,
            Rounding::same(5.0),
            if h_active {
                t.scrollbar_thumb_active
            } else {
                t.scrollbar_thumb
            },
        );
        p.rect_filled(
            v_thumb,
            Rounding::same(5.0),
            if v_active {
                t.scrollbar_thumb_active
            } else {
                t.scrollbar_thumb
            },
        );

        consumed
    }

    fn compute_floating_confirm_bar_rect(
        &self,
        cur_idx: usize,
        canvas_rect: Rect,
        image_rect: Rect,
    ) -> Option<Rect> {
        if !matches!(self.interaction, CanvasInteraction::None) || self.any_modal_open() {
            return None;
        }
        let sel_idx = self.selected_box?;
        let bbox = self.entries.get(cur_idx)?.boxes.get(sel_idx)?;
        if !self.is_class_visible(bbox.class_id) {
            return None;
        }

        let box_rect = bbox.to_screen_rect(image_rect);
        if !canvas_rect.intersects(box_rect) {
            return None;
        }

        let bar_w = 276.0;
        let bar_h = 30.0;
        let x = box_rect.left().clamp(
            canvas_rect.left() + 8.0,
            (canvas_rect.right() - bar_w - 8.0).max(canvas_rect.left() + 8.0),
        );
        let y = if box_rect.bottom() + bar_h + 48.0 <= canvas_rect.bottom() {
            box_rect.bottom() + 6.0
        } else {
            (box_rect.top() - bar_h - 6.0).max(canvas_rect.top() + 8.0)
        };

        Some(Rect::from_min_size(Pos2::new(x, y), Vec2::new(bar_w, bar_h)))
    }

    fn floating_bar_subrects(&self, bar_rect: Rect) -> (Rect, Rect, Rect, Rect) {
        let y0 = bar_rect.top() + 4.0;
        let y1 = bar_rect.bottom() - 4.0;

        let class_btn = Rect::from_min_max(
            Pos2::new(bar_rect.left() + 4.0, y0),
            Pos2::new(bar_rect.left() + 104.0, y1),
        );
        let copy_btn = Rect::from_min_max(
            Pos2::new(class_btn.right() + 4.0, y0),
            Pos2::new(class_btn.right() + 50.0, y1),
        );
        let confirm_btn = Rect::from_min_max(
            Pos2::new(copy_btn.right() + 4.0, y0),
            Pos2::new(copy_btn.right() + 92.0, y1),
        );
        let del_btn = Rect::from_min_max(
            Pos2::new(confirm_btn.right() + 4.0, y0),
            Pos2::new(bar_rect.right() - 4.0, y1),
        );
        (class_btn, copy_btn, confirm_btn, del_btn)
    }

    fn process_floating_confirm_bar_clicks(
        &mut self,
        ctx: &Context,
        bar_rect: Rect,
        pointer_pos: Option<Pos2>,
        already_consumed: bool,
    ) -> bool {
        if already_consumed {
            return false;
        }
        let Some(pos) = pointer_pos else {
            return false;
        };
        if !bar_rect.contains(pos) {
            return false;
        }

        ctx.set_cursor_icon(CursorIcon::PointingHand);
        if ctx.input(|i| i.pointer.button_pressed(PointerButton::Primary)) {
            let (class_btn, copy_btn, confirm_btn, del_btn) = self.floating_bar_subrects(bar_rect);
            if class_btn.contains(pos) {

                if let (Some(cur_idx), Some(sel_idx)) = (self.current_idx, self.selected_box) {
                    if let Some(cur_cid) = self
                        .entries
                        .get(cur_idx)
                        .and_then(|e| e.boxes.get(sel_idx))
                        .map(|b| b.class_id)
                    {
                        if !self.classes.is_empty() {
                            let pos_idx = self
                                .classes
                                .iter()
                                .position(|c| c.id == cur_cid)
                                .unwrap_or(0);
                            let next_cid = self.classes[(pos_idx + 1) % self.classes.len()].id;
                            self.assign_or_select_class(next_cid);
                        }
                    }
                }
                return true;
            }
            if copy_btn.contains(pos) {
                self.copy_boxes_to_clipboard(false);
                return true;
            }
            if confirm_btn.contains(pos) {
                self.confirm_and_deselect_box();
                return true;
            }
            if del_btn.contains(pos) {
                self.delete_selected_box();
                return true;
            }
        }
        true
    }

    fn paint_floating_confirm_bar(
        &self,
        painter: &Painter,
        cur_idx: usize,
        bar_rect: Rect,
        pointer_pos: Option<Pos2>,
    ) {
        let t = self.theme();
        let Some(sel_idx) = self.selected_box else {
            return;
        };
        let Some(bbox) = self.entries.get(cur_idx).and_then(|e| e.boxes.get(sel_idx)) else {
            return;
        };

        painter.rect_filled(
            bar_rect.translate(Vec2::new(0.0, 2.0)),
            Rounding::same(7.0),
            Color32::from_black_alpha(55),
        );
        painter.rect(
            bar_rect,
            Rounding::same(7.0),
            t.bg_panel,
            Stroke::new(1.2_f32, t.purple_border),
        );

        let (class_btn, copy_btn, confirm_btn, del_btn) = self.floating_bar_subrects(bar_rect);

        let cls_col = self.class_color(bbox.class_id);
        let cls_fg = self.class_pill_text_color(bbox.class_id);
        painter.rect_filled(class_btn, Rounding::same(4.0), cls_col);
        painter.text(
            class_btn.center(),
            Align2::CENTER_CENTER,
            truncate_filename(&format!("{}: {}", bbox.class_id, self.class_name(bbox.class_id)), 13),
            FontId::proportional(10.8),
            cls_fg,
        );

        let copy_hov = pointer_pos.map(|p| copy_btn.contains(p)).unwrap_or(false);
        painter.rect_filled(
            copy_btn,
            Rounding::same(4.0),
            if copy_hov { t.purple_soft } else { t.bg_pill },
        );
        painter.text(
            copy_btn.center(),
            Align2::CENTER_CENTER,
            "Copy",
            FontId::proportional(10.8),
            t.text_primary,
        );

        let confirm_hov = pointer_pos.map(|p| confirm_btn.contains(p)).unwrap_or(false);
        painter.rect_filled(
            confirm_btn,
            Rounding::same(4.0),
            if confirm_hov {
                Color32::from_rgb(21, 128, 61)
            } else {
                t.green_solid
            },
        );
        painter.text(
            confirm_btn.center(),
            Align2::CENTER_CENTER,
            "OK [Enter]",
            FontId::proportional(11.0),
            Color32::WHITE,
        );

        let del_hov = pointer_pos.map(|p| del_btn.contains(p)).unwrap_or(false);
        painter.rect_filled(
            del_btn,
            Rounding::same(4.0),
            if del_hov { t.red_hover_bg } else { t.bg_pill },
        );
        painter.text(
            del_btn.center(),
            Align2::CENTER_CENTER,
            "×",
            FontId::proportional(13.5),
            t.red_fg,
        );
    }

    fn bottom_hud_rects(&self, canvas_rect: Rect) -> (Rect, Rect, Rect) {
        let bar = Rect::from_min_size(
            Pos2::new(canvas_rect.left() + 12.0, canvas_rect.bottom() - 40.0),
            Vec2::new(365.0, 28.0),
        );
        let touchpad_btn = Rect::from_min_max(
            Pos2::new(bar.right() - 178.0, bar.top() + 3.0),
            Pos2::new(bar.right() - 48.0, bar.bottom() - 3.0),
        );
        let fit_btn = Rect::from_min_max(
            Pos2::new(bar.right() - 44.0, bar.top() + 3.0),
            Pos2::new(bar.right() - 5.0, bar.bottom() - 3.0),
        );
        (bar, touchpad_btn, fit_btn)
    }

    fn process_bottom_hud_clicks(
        &mut self,
        ctx: &Context,
        canvas_rect: Rect,
        pointer_pos: Option<Pos2>,
        already_consumed: bool,
    ) -> bool {
        if already_consumed || self.any_modal_open() {
            return false;
        }
        let Some(pos) = pointer_pos else {
            return false;
        };
        let (bar, touchpad_btn, fit_btn) = self.bottom_hud_rects(canvas_rect);
        if !bar.contains(pos) {
            return false;
        }

        if touchpad_btn.contains(pos) || fit_btn.contains(pos) {
            ctx.set_cursor_icon(CursorIcon::PointingHand);
        }
        if ctx.input(|i| i.pointer.button_pressed(PointerButton::Primary)) {
            if touchpad_btn.contains(pos) {
                self.config.touchpad_pan = !self.config.touchpad_pan;
                let _ = self.config.save();
                return true;
            }
            if fit_btn.contains(pos) {
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
                return true;
            }
        }
        true
    }

    fn paint_bottom_hud_visuals(
        &self,
        painter: &Painter,
        canvas_rect: Rect,
        dims: (u32, u32),
        pointer_pos: Option<Pos2>,
    ) {
        let t = self.theme();
        let (bar, touchpad_btn, fit_btn) = self.bottom_hud_rects(canvas_rect);

        painter.rect(
            bar,
            Rounding::same(14.0),
            t.hud_bg,
            Stroke::new(1.0_f32, t.border),
        );

        let info = format!("{}×{}  •  {:.0}%", dims.0, dims.1, self.zoom * 100.0);
        painter.text(
            Pos2::new(bar.left() + 11.0, bar.center().y),
            Align2::LEFT_CENTER,
            info,
            FontId::proportional(11.5),
            t.text_primary,
        );

        let tp_hov = pointer_pos.map(|p| touchpad_btn.contains(p)).unwrap_or(false);
        let (tp_txt, tp_bg, tp_fg) = if self.config.touchpad_pan {
            ("Touchpad: 2-Finger Pan", t.purple_soft, t.purple)
        } else {
            ("Mouse: Wheel Zoom", t.bg_pill, t.text_muted)
        };
        painter.rect(
            touchpad_btn,
            Rounding::same(10.0),
            if tp_hov { t.bg_hover } else { tp_bg },
            Stroke::new(
                1.0_f32,
                if self.config.touchpad_pan {
                    t.purple_border
                } else {
                    t.border
                },
            ),
        );
        painter.text(
            touchpad_btn.center(),
            Align2::CENTER_CENTER,
            tp_txt,
            FontId::proportional(10.5),
            tp_fg,
        );

        let fit_hov = pointer_pos.map(|p| fit_btn.contains(p)).unwrap_or(false);
        painter.rect_filled(
            fit_btn,
            Rounding::same(10.0),
            if fit_hov { t.purple_soft } else { t.bg_pill },
        );
        painter.text(
            fit_btn.center(),
            Align2::CENTER_CENTER,
            "Fit",
            FontId::proportional(10.8),
            t.text_primary,
        );
    }

    fn process_canvas_box_interactions(
        &mut self,
        ctx: &Context,
        cur_idx: usize,
        canvas_rect: Rect,
        image_rect: Rect,
        pointer_pos: Option<Pos2>,
    ) {
        let primary_pressed = ctx.input(|i| i.pointer.button_pressed(PointerButton::Primary));
        let primary_down = ctx.input(|i| i.pointer.button_down(PointerButton::Primary));

        if !matches!(self.interaction, CanvasInteraction::None) {
            if primary_down {
                if let Some(pos) = pointer_pos {
                    let raw_norm = screen_to_raw_norm(pos, image_rect);
                    let clamped_norm = (raw_norm.0.clamp(0.0, 1.0), raw_norm.1.clamp(0.0, 1.0));

                    match &mut self.interaction {
                        CanvasInteraction::Drawing { current_norm, .. } => {
                            *current_norm = clamped_norm;
                            ctx.set_cursor_icon(CursorIcon::Crosshair);
                        }
                        CanvasInteraction::Moving {
                            box_idx,
                            start_raw_norm,
                            orig_box,
                            moved,
                            ..
                        } => {
                            let dx = raw_norm.0 - start_raw_norm.0;
                            let dy = raw_norm.1 - start_raw_norm.1;
                            if dx.abs() > 1e-5 || dy.abs() > 1e-5 {
                                let updated = orig_box.translated_clamped(dx, dy);
                                if let Some(slot) = self.entries[cur_idx].boxes.get_mut(*box_idx) {
                                    *slot = updated;
                                    *moved = true;
                                }
                            }
                            ctx.set_cursor_icon(CursorIcon::Grabbing);
                        }
                        CanvasInteraction::Resizing {
                            box_idx,
                            handle,
                            orig_class_id,
                            orig_corners,
                            resized,
                            ..
                        } => {
                            let (x0, y0, x1, y1) = handle.apply_to_corners(
                                *orig_corners,
                                clamped_norm.0,
                                clamped_norm.1,
                            );
                            if let Some(updated) =
                                BBox::from_corners_norm(*orig_class_id, x0, y0, x1, y1)
                            {
                                if let Some(slot) = self.entries[cur_idx].boxes.get_mut(*box_idx) {
                                    *slot = updated;
                                    *resized = true;
                                }
                            }
                            ctx.set_cursor_icon(handle.cursor_icon());
                        }
                        CanvasInteraction::None
                        | CanvasInteraction::ScrollingH { .. }
                        | CanvasInteraction::ScrollingV { .. } => {}
                    }
                }
                return;
            } else {
                let finished = std::mem::replace(&mut self.interaction, CanvasInteraction::None);
                match finished {
                    CanvasInteraction::Drawing {
                        start_norm,
                        current_norm,
                    } => {
                        let p0 = norm_to_screen(start_norm, image_rect);
                        let p1 = norm_to_screen(current_norm, image_rect);
                        let drawn_rect = Rect::from_two_pos(p0, p1);

                        if drawn_rect.width() >= MIN_DRAW_SCREEN_PX
                            && drawn_rect.height() >= MIN_DRAW_SCREEN_PX
                        {
                            self.ensure_valid_active_class();
                            if let Some(new_box) = BBox::from_corners_norm(
                                self.active_class_id,
                                start_norm.0,
                                start_norm.1,
                                current_norm.0,
                                current_norm.1,
                            ) {
                                if let Some(cls) =
                                    self.classes.iter_mut().find(|c| c.id == self.active_class_id)
                                {
                                    cls.visible = true;
                                }
                                let entry = &mut self.entries[cur_idx];
                                entry.push_undo_snapshot();
                                entry.boxes.push(new_box);
                                self.selected_box = Some(entry.boxes.len() - 1);
                                self.trigger_auto_save();
                            }
                        }
                    }
                    CanvasInteraction::Moving {
                        pre_drag_snapshot,
                        moved,
                        ..
                    } => {
                        if moved {
                            self.entries[cur_idx].push_custom_undo_snapshot(pre_drag_snapshot);
                            self.trigger_auto_save();
                        }
                    }
                    CanvasInteraction::Resizing {
                        pre_drag_snapshot,
                        resized,
                        ..
                    } => {
                        if resized {
                            self.entries[cur_idx].push_custom_undo_snapshot(pre_drag_snapshot);
                            self.trigger_auto_save();
                        }
                    }
                    CanvasInteraction::None
                    | CanvasInteraction::ScrollingH { .. }
                    | CanvasInteraction::ScrollingV { .. } => {}
                }
                return;
            }
        }

        let Some(pos) = pointer_pos else {
            return;
        };
        if !canvas_rect.contains(pos) {
            return;
        }

        if let Some(sel_idx) = self.selected_box {
            if let Some(sel_box) = self.entries[cur_idx].boxes.get(sel_idx).copied() {
                if self.is_class_visible(sel_box.class_id) {
                    let sel_rect = sel_box.to_screen_rect(image_rect);
                    if let Some(handle) = hit_test_resize_handles(sel_rect, pos) {
                        ctx.set_cursor_icon(handle.cursor_icon());
                        self.hovered_box = Some(sel_idx);
                        if primary_pressed {
                            let snapshot = self.entries[cur_idx].boxes.clone();
                            self.interaction = CanvasInteraction::Resizing {
                                box_idx: sel_idx,
                                handle,
                                orig_class_id: sel_box.class_id,
                                orig_corners: sel_box.corners_norm(),
                                pre_drag_snapshot: snapshot,
                                resized: false,
                            };
                        }
                        return;
                    }
                }
            }
        }

        if self.active_tool == ActiveTool::Draw {
            ctx.set_cursor_icon(CursorIcon::Crosshair);
            self.hovered_box = None;
            if primary_pressed && image_rect.expand(16.0).contains(pos) {
                self.selected_box = None;
                let raw = screen_to_raw_norm(pos, image_rect);
                let clamped = (raw.0.clamp(0.0, 1.0), raw.1.clamp(0.0, 1.0));
                self.interaction = CanvasInteraction::Drawing {
                    start_norm: clamped,
                    current_norm: clamped,
                };
            }
            return;
        }

        let visible_ids: HashSet<u32> = self
            .classes
            .iter()
            .filter(|c| c.visible)
            .map(|c| c.id)
            .collect();
        let hit_box =
            hit_test_smallest_visible_box(&self.entries[cur_idx].boxes, &visible_ids, image_rect, pos);
        self.hovered_box = hit_box;

        if let Some(b_idx) = hit_box {
            ctx.set_cursor_icon(CursorIcon::Move);
            if primary_pressed {
                self.selected_box = Some(b_idx);
                let orig_box = self.entries[cur_idx].boxes[b_idx];
                let raw_norm = screen_to_raw_norm(pos, image_rect);
                let snapshot = self.entries[cur_idx].boxes.clone();
                self.interaction = CanvasInteraction::Moving {
                    box_idx: b_idx,
                    start_raw_norm: raw_norm,
                    orig_box,
                    pre_drag_snapshot: snapshot,
                    moved: false,
                };
            }
        } else {
            if image_rect.contains(pos) {
                ctx.set_cursor_icon(CursorIcon::Crosshair);
            }
            if primary_pressed {
                self.selected_box = None;
                if image_rect.expand(12.0).contains(pos) {
                    let raw = screen_to_raw_norm(pos, image_rect);
                    let clamped = (raw.0.clamp(0.0, 1.0), raw.1.clamp(0.0, 1.0));
                    self.interaction = CanvasInteraction::Drawing {
                        start_norm: clamped,
                        current_norm: clamped,
                    };
                }
            }
        }
    }

    fn paint_roboflow_boxes(
        &self,
        painter: &Painter,
        cur_idx: usize,
        canvas_rect: Rect,
        image_rect: Rect,
    ) {
        let t = self.theme();
        let boxes = &self.entries[cur_idx].boxes;
        let focus_idx = self.selected_box.or(self.hovered_box);

        if self.config.focus_dim && self.active_tool != ActiveTool::Draw {
            if let Some(f_idx) = focus_idx {
                if let Some(fb) = boxes.get(f_idx) {
                    if self.is_class_visible(fb.class_id) {
                        let f_rect = fb.to_screen_rect(image_rect).intersect(image_rect);
                        let dim = Color32::from_black_alpha(78);
                        if f_rect.top() > image_rect.top() {
                            painter.rect_filled(
                                Rect::from_min_max(
                                    image_rect.left_top(),
                                    Pos2::new(image_rect.right(), f_rect.top()),
                                ),
                                Rounding::ZERO,
                                dim,
                            );
                        }
                        if f_rect.bottom() < image_rect.bottom() {
                            painter.rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(image_rect.left(), f_rect.bottom()),
                                    image_rect.right_bottom(),
                                ),
                                Rounding::ZERO,
                                dim,
                            );
                        }
                        if f_rect.left() > image_rect.left() {
                            painter.rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(image_rect.left(), f_rect.top()),
                                    Pos2::new(f_rect.left(), f_rect.bottom()),
                                ),
                                Rounding::ZERO,
                                dim,
                            );
                        }
                        if f_rect.right() < image_rect.right() {
                            painter.rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(f_rect.right(), f_rect.top()),
                                    Pos2::new(image_rect.right(), f_rect.bottom()),
                                ),
                                Rounding::ZERO,
                                dim,
                            );
                        }
                    }
                }
            }
        }

        for pass in 0..2 {
            for (idx, bbox) in boxes.iter().enumerate() {
                if !self.is_class_visible(bbox.class_id) {
                    continue;
                }
                let is_selected = self.selected_box == Some(idx);
                let is_hovered = self.hovered_box == Some(idx);
                let is_top = is_selected || is_hovered;
                if (pass == 0 && is_top) || (pass == 1 && !is_top) {
                    continue;
                }

                let rect = bbox.to_screen_rect(image_rect);
                if !canvas_rect.intersects(rect.expand(24.0)) {
                    continue;
                }

                let color = self.class_color(bbox.class_id);
                let stroke_w: f32 = if is_selected {
                    2.5
                } else if is_hovered {
                    2.2
                } else {
                    1.6
                };

                painter.rect_filled(
                    rect,
                    Rounding::ZERO,
                    self.class_fill_color(bbox.class_id, is_selected, is_hovered),
                );
                painter.rect_stroke(rect, Rounding::ZERO, Stroke::new(stroke_w, color));

                if is_top || self.config.show_all_labels {
                    let cname = self.class_name(bbox.class_id);
                    if is_top && !self.config.show_all_labels {
                        let label_pos = Pos2::new(
                            rect.left(),
                            (rect.top() - 20.0).max(canvas_rect.top() + 4.0),
                        );
                        let font = FontId::proportional(13.5);
                        painter.text(
                            label_pos + Vec2::new(1.0, 1.0),
                            Align2::LEFT_TOP,
                            &cname,
                            font.clone(),
                            Color32::from_black_alpha(190),
                        );
                        painter.text(label_pos, Align2::LEFT_TOP, cname, font, Color32::WHITE);
                    } else {
                        let pill_fg = self.class_pill_text_color(bbox.class_id);
                        let galley =
                            painter.layout_no_wrap(cname, FontId::proportional(11.0), pill_fg);
                        let pill_size = galley.size() + Vec2::new(8.0, 3.0);
                        let pill_y = if rect.top() - pill_size.y >= canvas_rect.top() + 2.0 {
                            rect.top() - pill_size.y
                        } else {
                            rect.top()
                        };
                        let pill_rect =
                            Rect::from_min_size(Pos2::new(rect.left(), pill_y), pill_size);
                        painter.rect_filled(pill_rect, Rounding::same(2.0), color);
                        painter.galley(
                            Pos2::new(pill_rect.left() + 4.0, pill_rect.top() + 1.5),
                            galley,
                            pill_fg,
                        );
                    }
                }

                if is_selected {
                    for handle in ResizeHandle::ALL {
                        let hp = handle.position(rect);
                        let h_rect = Rect::from_center_size(hp, Vec2::splat(7.5));
                        painter.rect_filled(h_rect, Rounding::same(1.5), Color32::WHITE);
                        painter.rect_stroke(
                            h_rect,
                            Rounding::same(1.5),
                            Stroke::new(1.4_f32, t.purple),
                        );
                    }
                }
            }
        }
    }

    fn paint_draw_overlay(
        &self,
        painter: &Painter,
        canvas_rect: Rect,
        image_rect: Rect,
        dims: (u32, u32),
        pointer_pos: Option<Pos2>,
        pan_active: bool,
    ) {
        let color = self.class_color(self.active_class_id);
        let pill_fg = self.class_pill_text_color(self.active_class_id);
        let is_drawing = matches!(self.interaction, CanvasInteraction::Drawing { .. });

        if (self.active_tool == ActiveTool::Draw || is_drawing)
            && !pan_active
            && !self.any_modal_open()
        {
            if let Some(pos) = pointer_pos {
                if canvas_rect.contains(pos) {
                    draw_dashed_line(
                        painter,
                        Pos2::new(pos.x, canvas_rect.top()),
                        Pos2::new(pos.x, canvas_rect.bottom()),
                        5.0,
                        4.0,
                        Stroke::new(1.1_f32, Color32::from_white_alpha(230)),
                        Stroke::new(1.1_f32, Color32::from_black_alpha(75)),
                    );
                    draw_dashed_line(
                        painter,
                        Pos2::new(canvas_rect.left(), pos.y),
                        Pos2::new(canvas_rect.right(), pos.y),
                        5.0,
                        4.0,
                        Stroke::new(1.1_f32, Color32::from_white_alpha(230)),
                        Stroke::new(1.1_f32, Color32::from_black_alpha(75)),
                    );
                }
            }
        }

        if let CanvasInteraction::Drawing {
            start_norm,
            current_norm,
        } = self.interaction
        {
            let p0 = norm_to_screen(start_norm, image_rect);
            let p1 = norm_to_screen(current_norm, image_rect);
            let rect = Rect::from_two_pos(p0, p1);

            painter.rect_filled(
                rect,
                Rounding::ZERO,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 34),
            );
            painter.rect_stroke(rect, Rounding::ZERO, Stroke::new(2.0_f32, color));

            let pw = ((current_norm.0 - start_norm.0).abs() * dims.0 as f32).round() as u32;
            let ph = ((current_norm.1 - start_norm.1).abs() * dims.1 as f32).round() as u32;
            let tag = format!(
                "{}  {}×{}px",
                self.class_name(self.active_class_id),
                pw,
                ph
            );
            let galley = painter.layout_no_wrap(tag, FontId::proportional(11.5), pill_fg);
            let pill_rect = Rect::from_min_size(
                Pos2::new(rect.left(), (rect.top() - 20.0).max(canvas_rect.top() + 4.0)),
                galley.size() + Vec2::new(8.0, 3.0),
            );
            painter.rect_filled(pill_rect, Rounding::same(3.0), color);
            painter.galley(
                Pos2::new(pill_rect.left() + 4.0, pill_rect.top() + 1.5),
                galley,
                pill_fg,
            );
        }
    }

    fn render_welcome_and_recent_projects(&mut self, ui: &mut Ui, canvas_rect: Rect) {
        let t = self.theme();
        let has_recents = !self.config.recent_projects.is_empty();
        let card_h = if has_recents { 420.0 } else { 270.0 };
        let card_rect = Rect::from_center_size(canvas_rect.center(), Vec2::new(540.0, card_h));

        let painter = ui.painter();
        painter.rect_filled(
            card_rect.translate(Vec2::new(0.0, 3.0)),
            Rounding::same(12.0),
            Color32::from_black_alpha(18),
        );
        painter.rect(
            card_rect,
            Rounding::same(12.0),
            t.bg_panel,
            Stroke::new(1.0_f32, t.border),
        );

        let mut open_recent: Option<PathBuf> = None;
        let mut remove_recent: Option<PathBuf> = None;
        let mut preset_pick: Option<ClassPreset> = None;

        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(card_rect.shrink(24.0))
                .layout(Layout::top_down(Align::Center)),
        );
        child.label(
            RichText::new("label-rs — Fast YOLO Labeling Studio")
                .strong()
                .size(20.0)
                .color(t.text_primary),
        );
        child.add_space(4.0);
        child.label(
            RichText::new(
                "Drop any dataset folder, images (.jpg/.png), or data.yaml here to start.",
            )
            .size(12.8)
            .color(t.text_muted),
        );
        child.add_space(14.0);

        child.horizontal(|ui| {
            ui.add_space(80.0);
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Open Dataset Folder")
                            .strong()
                            .size(13.5)
                            .color(Color32::WHITE),
                    )
                    .fill(t.purple)
                    .rounding(Rounding::same(8.0))
                    .min_size(Vec2::new(190.0, 36.0)),
                )
                .clicked()
            {
                self.open_folder_dialog();
            }

            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Configure Classes")
                            .size(13.0)
                            .color(t.text_primary),
                    )
                    .fill(t.bg_pill)
                    .stroke(Stroke::new(1.0_f32, t.border))
                    .rounding(Rounding::same(8.0))
                    .min_size(Vec2::new(140.0, 36.0)),
                )
                .clicked()
            {
                self.show_class_manager = true;
            }
        });

        child.add_space(12.0);
        child.horizontal(|ui| {
            ui.add_space(28.0);
            ui.label(RichText::new("Quick Preset:").size(11.5).color(t.text_muted));
            for pre in &self.builtin_presets {
                let short = pre.name.split('(').next().unwrap_or(&pre.name).trim();
                if ui
                    .add(
                        egui::Button::new(RichText::new(short).size(11.2).color(t.purple))
                            .fill(t.purple_soft)
                            .rounding(Rounding::same(10.0)),
                    )
                    .clicked()
                {
                    preset_pick = Some(pre.clone());
                }
            }
        });

        if has_recents {
            child.add_space(12.0);
            child.separator();
            child.add_space(6.0);
            child.with_layout(Layout::top_down(Align::LEFT), |ui| {
                ui.label(
                    RichText::new("Recent Projects")
                        .strong()
                        .size(13.0)
                        .color(t.text_primary),
                );
                ui.add_space(4.0);
                ScrollArea::vertical()
                    .id_salt("lrs_welcome_recents")
                    .max_height(155.0)
                    .show(ui, |ui| {
                        for rp in &self.config.recent_projects {
                            ui.horizontal(|ui| {
                                let btn = egui::Button::new(
                                    RichText::new(format!(
                                        "{}   ({} frames)  —  {}",
                                        rp.name,
                                        rp.frame_count,
                                        truncate_filename(&rp.path.display().to_string(), 38)
                                    ))
                                    .size(12.0)
                                    .color(t.text_primary),
                                )
                                .fill(t.bg_pill)
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(ui.available_width() - 32.0, 28.0));

                                if ui.add(btn).clicked() {
                                    open_recent = Some(rp.path.clone());
                                }
                                if ui
                                    .small_button("×")
                                    .on_hover_text("Remove from Recent Projects")
                                    .clicked()
                                {
                                    remove_recent = Some(rp.path.clone());
                                }
                            });
                            ui.add_space(2.0);
                        }
                    });
            });
        }

        if let Some(pre) = preset_pick {
            self.apply_preset(&pre);
        }
        if let Some(p) = remove_recent {
            self.config.remove_recent_project(&p);
        }
        if let Some(p) = open_recent {
            self.import_paths(&[p]);
        }
    }

    fn render_export_modal(&mut self, ctx: &Context) {
        if !self.show_export_modal {
            return;
        }
        let t = self.theme();

        let screen = ctx.screen_rect();
        egui::Area::new(Id::new("lrs_export_backdrop"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(rect, Rounding::ZERO, Color32::from_black_alpha(115));
            });

        let total = self.entries.len();
        let reviewed = self.entries.iter().filter(|e| e.status.is_reviewed()).count();

        let mut open = self.show_export_modal;
        let win_resp = egui::Window::new("Export YOLO Dataset (Roboflow / Ultralytics Ready)")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(430.0, 0.0))
            .frame(
                egui::Frame::window(&ctx.style())
                    .fill(t.bg_panel)
                    .rounding(Rounding::same(10.0))
                    .stroke(Stroke::new(1.0_f32, t.border))
                    .inner_margin(Margin::same(18.0)),
            )
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("Select frames to export:")
                        .strong()
                        .size(13.0)
                        .color(t.text_primary),
                );
                ui.add_space(8.0);

                ui.radio_value(
                    &mut self.export_filter,
                    ExportFilter::AllImages,
                    RichText::new(format!("All loaded images ({total} frames)"))
                        .size(13.0)
                        .color(t.text_primary),
                );
                ui.add_space(4.0);
                ui.radio_value(
                    &mut self.export_filter,
                    ExportFilter::ReviewedOnly,
                    RichText::new(format!("Reviewed only ({reviewed} frames)"))
                        .size(13.0)
                        .color(t.text_primary),
                );

                ui.add_space(12.0);
                egui::Frame::none()
                    .fill(t.bg_canvas)
                    .rounding(Rounding::same(6.0))
                    .stroke(Stroke::new(1.0_f32, t.border))
                    .inner_margin(Margin::same(10.0))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Output Structure ({} Dynamic Classes)",
                                self.classes.len()
                            ))
                            .strong()
                            .size(11.5)
                            .color(t.text_primary),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(
                                "• images/  — original filenames preserved\n• labels/  — normalized 6-decimal YOLO .txt (empty .txt for 0-object frames)\n• data.yaml — generated automatically from your active class schema",
                            )
                            .size(11.5)
                            .color(t.text_muted),
                        );
                    });

                if let Some(sum) = &self.last_export_summary {
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(format!(
                            "Last export: {} imgs, {} boxes -> {}",
                            sum.exported_images,
                            sum.exported_boxes,
                            sum.output_dir.display()
                        ))
                        .size(11.0)
                        .color(t.green_fg),
                    );
                }

                ui.add_space(14.0);
                let can_export = match self.export_filter {
                    ExportFilter::AllImages => total > 0,
                    ExportFilter::ReviewedOnly => reviewed > 0,
                };

                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let cta = egui::Button::new(
                            RichText::new("Choose Folder & Export")
                                .strong()
                                .size(13.0)
                                .color(Color32::WHITE),
                        )
                        .fill(t.purple)
                        .rounding(Rounding::same(6.0))
                        .min_size(Vec2::new(175.0, 34.0));

                        if ui.add_enabled(can_export, cta).clicked() {
                            self.run_roboflow_export();
                        }

                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Cancel").size(13.0).color(t.text_primary),
                                )
                                .fill(t.bg_pill)
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(80.0, 34.0)),
                            )
                            .clicked()
                        {
                            self.show_export_modal = false;
                        }
                    });
                });
            });

        if let Some(ir) = win_resp {
            ctx.move_to_top(ir.response.layer_id);
        }

        if !open {
            self.show_export_modal = false;
        }
    }

    fn render_drop_hover_overlay(&self, ctx: &Context) {
        if !ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            return;
        }
        let t = self.theme();
        let screen = ctx.screen_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            Id::new("lrs_drop_overlay"),
        ));
        painter.rect_filled(
            screen,
            Rounding::ZERO,
            Color32::from_rgba_unmultiplied(103, 6, 206, 45),
        );
        painter.rect_stroke(
            screen.shrink(20.0),
            Rounding::same(12.0),
            Stroke::new(2.5_f32, t.purple),
        );
        let pill = Rect::from_center_size(screen.center(), Vec2::new(430.0, 56.0));
        painter.rect(
            pill,
            Rounding::same(10.0),
            t.bg_panel,
            Stroke::new(1.5_f32, t.purple),
        );
        painter.text(
            pill.center(),
            Align2::CENTER_CENTER,
            "Drop folder, images (.jpg / .png), or data.yaml",
            FontId::proportional(17.0),
            t.purple,
        );
    }

    fn pick_onnx_model_dialog(&mut self) {
        let mut dlg = rfd::FileDialog::new()
            .set_title("Select YOLOv8 / YOLOv11 ONNX Model (.onnx)")
            .add_filter("ONNX Model (.onnx)", &["onnx"]);
        if let Some(existing) = &self.config.yolo.model_path {
            if let Some(parent) = existing.parent() {
                dlg = dlg.set_directory(parent);
            }
        } else if let Some(root) = &self.dataset_root {
            dlg = dlg.set_directory(root);
        }
        if let Some(path) = dlg.pick_file() {
            self.config.yolo.model_path = Some(path);
            let _ = self.config.save();
        }
    }

    fn run_or_open_auto_label_for_current_frame(&mut self) {
        if self.entries.is_empty() {
            self.set_banner(StatusBannerKind::Warning, "Open a dataset before running Auto Label.");
            return;
        }
        let has_valid_model = self
            .config
            .yolo
            .model_path
            .as_ref()
            .map(|p| p.is_file())
            .unwrap_or(false);
        if !has_valid_model {
            self.show_auto_label_modal = true;
            return;
        }
        if let Some(cur_idx) = self.current_idx {
            self.dispatch_auto_label_for_indices(vec![cur_idx]);
        }
    }

    fn dispatch_auto_label_for_indices(&mut self, indices: Vec<usize>) {
        if self.yolo_worker.is_busy() {
            self.set_banner(
                StatusBannerKind::Warning,
                "Auto Label is currently running. Click Cancel to stop it first.",
            );
            return;
        }
        let Some(model_path) = self.config.yolo.model_path.clone() else {
            self.set_banner(
                StatusBannerKind::Warning,
                "Please select a YOLO .onnx model file first.",
            );
            return;
        };
        if !model_path.is_file() {
            self.set_banner(
                StatusBannerKind::Error,
                format!("ONNX model not found: {}", model_path.display()),
            );
            return;
        }
        if indices.is_empty() {
            self.set_banner(StatusBannerKind::Warning, "No matching frames to run Auto Label on.");
            return;
        }

        let frames: Vec<FrameJobItem> = indices
            .into_iter()
            .filter_map(|idx| {
                self.entries.get(idx).map(|e| FrameJobItem {
                    entry_idx: idx,
                    image_path: e.image_path.clone(),
                })
            })
            .collect();

        let total = frames.len();
        let job = AutoLabelJob {
            model_path,
            settings: self.config.yolo.clone(),
            project_classes: self.classes.clone(),
            frames,
        };

        match self.yolo_worker.start_job(job) {
            Ok(()) => {
                self.yolo_progress_text = Some(format!("Starting YOLO on {total} frame(s)..."));
                self.yolo_progress_ratio = Some(0.0);
            }
            Err(err) => self.set_banner(StatusBannerKind::Error, err),
        }
    }

    fn poll_yolo_events(&mut self) {
        let mut need_save = false;
        while let Ok(ev) = self.yolo_worker.event_rx.try_recv() {
            match ev {
                AutoLabelEvent::Status(msg) => {
                    self.yolo_progress_text = Some(msg);
                }
                AutoLabelEvent::FrameDetected {
                    entry_idx,
                    image_path,
                    boxes,
                    done_count,
                    total_count,
                } => {
                    let ratio = if total_count > 0 {
                        done_count as f32 / total_count as f32
                    } else {
                        1.0
                    };
                    self.yolo_progress_ratio = Some(ratio);
                    self.yolo_progress_text =
                        Some(format!("Detecting {done_count} / {total_count} frames..."));

                    if let Some(entry) = self.entries.get_mut(entry_idx) {
                        if entry.image_path == image_path {
                            entry.push_undo_snapshot();
                            if self.config.yolo.replace_existing {
                                entry.boxes = boxes;
                            } else {
                                for nb in boxes {
                                    let dup = entry
                                        .boxes
                                        .iter()
                                        .any(|eb| bbox_iou_norm(eb, &nb) > 0.50);
                                    if !dup {
                                        entry.boxes.push(nb);
                                    }
                                }
                            }
                            let _ = crate::io::sync_single_entry_yolo_label(
                                entry,
                                self.dataset_root.as_deref(),
                            );
                            need_save = true;
                        }
                    }
                }
                AutoLabelEvent::Finished {
                    processed_frames,
                    total_boxes_added,
                    cancelled,
                } => {
                    self.yolo_progress_text = None;
                    self.yolo_progress_ratio = None;
                    self.selected_box = None;
                    need_save = true;
                    let note = if cancelled {
                        format!(
                            "Auto Label cancelled after {processed_frames} frame(s) ({total_boxes_added} boxes detected)."
                        )
                    } else {
                        format!(
                            "Auto Label finished: detected {total_boxes_added} box(es) across {processed_frames} frame(s) [Ctrl+Z to undo]."
                        )
                    };
                    self.set_banner(StatusBannerKind::Success, note);
                }
                AutoLabelEvent::Error(err) => {
                    self.yolo_progress_text = None;
                    self.yolo_progress_ratio = None;
                    self.set_banner(StatusBannerKind::Error, err);
                }
            }
        }

        if need_save {
            self.trigger_auto_save();
        }
    }

    fn render_auto_label_modal(&mut self, ctx: &Context) {
        if !self.show_auto_label_modal {
            return;
        }
        let t = self.theme();
        let screen = ctx.screen_rect();

        egui::Area::new(Id::new("lrs_autolabel_backdrop"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(rect, Rounding::ZERO, Color32::from_black_alpha(115));
            });

        let mut open = self.show_auto_label_modal;
        let mut browse_model = false;
        let mut run_current = false;
        let mut run_empty = false;
        let mut run_all = false;
        let mut cancel_job = false;
        let mut settings_changed = false;

        let is_busy = self.yolo_worker.is_busy();
        let total_frames = self.entries.len();
        let empty_frames = self.entries.iter().filter(|e| e.boxes.is_empty()).count();
        let has_model = self
            .config
            .yolo
            .model_path
            .as_ref()
            .map(|p| p.is_file())
            .unwrap_or(false);
        let auto_hk = self.config.hotkeys.auto_label_frame.label();

        let win_resp = egui::Window::new("Auto Label — Pure-Rust YOLO (.onnx)")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(470.0, 0.0))
            .frame(
                egui::Frame::window(&ctx.style())
                    .fill(t.bg_panel)
                    .rounding(Rounding::same(10.0))
                    .stroke(Stroke::new(1.0_f32, t.border))
                    .inner_margin(Margin::same(18.0)),
            )
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("YOLO ONNX Model (.onnx)")
                        .strong()
                        .size(13.0)
                        .color(t.text_primary),
                );
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    let model_disp = self
                        .config
                        .yolo
                        .model_path
                        .as_ref()
                        .map(|p| truncate_filename(&p.display().to_string(), 42))
                        .unwrap_or_else(|| "No .onnx model selected yet...".to_string());

                    egui::Frame::none()
                        .fill(t.bg_pill)
                        .rounding(Rounding::same(6.0))
                        .stroke(Stroke::new(1.0_f32, t.border))
                        .inner_margin(Margin::symmetric(10.0, 6.0))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(model_disp)
                                    .size(12.0)
                                    .color(if has_model {
                                        t.text_primary
                                    } else {
                                        t.amber_fg
                                    }),
                            );
                        });

                    if ui
                        .add_enabled(!is_busy, egui::Button::new("Browse .onnx..."))
                        .clicked()
                    {
                        browse_model = true;
                    }
                });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(8.0);

                if ui
                    .checkbox(
                        &mut self.config.yolo.person_and_ball_only,
                        RichText::new("Detect Person & Ball only (for COCO 80-class models)")
                            .size(12.5)
                            .color(t.text_primary),
                    )
                    .on_hover_text(
                        "Automatically draws boxes for People (-> player) and Balls (-> ball). Afterwards you only need to change goalkeeper/referee classes or adjust box edges.",
                    )
                    .changed()
                {
                    settings_changed = true;
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Person / Object Conf:")
                            .size(12.0)
                            .color(t.text_muted),
                    );
                    if ui
                        .add(
                            egui::Slider::new(&mut self.config.yolo.person_conf, 0.05..=0.95)
                                .fixed_decimals(2),
                        )
                        .changed()
                    {
                        settings_changed = true;
                    }
                });

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Ball Conf (small/blurry):")
                            .size(12.0)
                            .color(t.text_muted),
                    );
                    if ui
                        .add(
                            egui::Slider::new(&mut self.config.yolo.ball_conf, 0.05..=0.95)
                                .fixed_decimals(2),
                        )
                        .changed()
                    {
                        settings_changed = true;
                    }
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Existing boxes:").size(12.0).color(t.text_muted));
                    if ui
                        .radio_value(
                            &mut self.config.yolo.replace_existing,
                            false,
                            "Merge (keep manual boxes)",
                        )
                        .changed()
                    {
                        settings_changed = true;
                    }
                    if ui
                        .radio_value(&mut self.config.yolo.replace_existing, true, "Replace")
                        .changed()
                    {
                        settings_changed = true;
                    }
                });

                if is_busy {
                    ui.add_space(12.0);
                    if let Some(txt) = &self.yolo_progress_text {
                        ui.label(RichText::new(txt).strong().size(12.0).color(t.purple));
                    }
                    let ratio = self.yolo_progress_ratio.unwrap_or(0.0);
                    ui.add(
                        egui::ProgressBar::new(ratio)
                            .desired_height(8.0)
                            .fill(t.purple),
                    );
                    ui.add_space(6.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Cancel").strong().color(Color32::WHITE),
                            )
                            .fill(t.red_fg)
                            .min_size(Vec2::new(100.0, 30.0)),
                        )
                        .clicked()
                    {
                        cancel_job = true;
                    }
                } else {
                    ui.add_space(14.0);
                    let can_run = has_model && total_frames > 0;

                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                can_run && self.current_idx.is_some(),
                                egui::Button::new(
                                    RichText::new(format!("Current Frame [{auto_hk}]"))
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .fill(t.purple)
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(150.0, 32.0)),
                            )
                            .clicked()
                        {
                            run_current = true;
                        }

                        if ui
                            .add_enabled(
                                can_run && empty_frames > 0,
                                egui::Button::new(
                                    RichText::new(format!("Empty Frames ({empty_frames})"))
                                        .color(t.text_primary),
                                )
                                .fill(t.bg_pill)
                                .stroke(Stroke::new(1.0_f32, t.border))
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(138.0, 32.0)),
                            )
                            .clicked()
                        {
                            run_empty = true;
                        }

                        if ui
                            .add_enabled(
                                can_run,
                                egui::Button::new(
                                    RichText::new(format!("All ({total_frames})"))
                                        .color(t.text_primary),
                                )
                                .fill(t.bg_pill)
                                .stroke(Stroke::new(1.0_f32, t.border))
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(85.0, 32.0)),
                            )
                            .clicked()
                        {
                            run_all = true;
                        }
                    });
                }
            });

        if let Some(ir) = win_resp {
            ctx.move_to_top(ir.response.layer_id);
        }
        if !open {
            self.show_auto_label_modal = false;
        }
        if settings_changed {
            let _ = self.config.save();
        }
        if browse_model {
            self.pick_onnx_model_dialog();
        }
        if cancel_job {
            self.yolo_worker.cancel();
        }
        if run_current {
            if let Some(cur) = self.current_idx {
                self.dispatch_auto_label_for_indices(vec![cur]);
                self.show_auto_label_modal = false;
            }
        } else if run_empty {
            let idxs: Vec<usize> = self
                .entries
                .iter()
                .enumerate()
                .filter_map(|(i, e)| if e.boxes.is_empty() { Some(i) } else { None })
                .collect();
            self.dispatch_auto_label_for_indices(idxs);
        } else if run_all {
            let idxs: Vec<usize> = (0..self.entries.len()).collect();
            self.dispatch_auto_label_for_indices(idxs);
        }
    }

    fn get_hotkey_for_slot(&self, slot: HotkeySlot) -> BindableKey {
        let hk = &self.config.hotkeys;
        match slot {
            HotkeySlot::DrawTool => hk.draw_tool,
            HotkeySlot::SelectTool => hk.select_tool,
            HotkeySlot::PanTool => hk.pan_tool,
            HotkeySlot::AutoLabelFrame => hk.auto_label_frame,
            HotkeySlot::ConfirmBox => hk.confirm_box,
            HotkeySlot::DeleteBox => hk.delete_box,
            HotkeySlot::PrevFrame => hk.prev_frame,
            HotkeySlot::NextFrame => hk.next_frame,
            HotkeySlot::ReviewAndNext => hk.review_and_next,
            HotkeySlot::CopyPrevFrame => hk.copy_prev_frame,
            HotkeySlot::PeekRawHold => hk.peek_raw_hold,
            HotkeySlot::FitView => hk.fit_view,
            HotkeySlot::SearchClass => hk.search_class,
            HotkeySlot::ToggleLabels => hk.toggle_labels,
            HotkeySlot::ToggleSpotlight => hk.toggle_spotlight,
            HotkeySlot::ToggleTheme => hk.toggle_theme,
            HotkeySlot::CtrlSave => hk.ctrl_save,
            HotkeySlot::CtrlUndo => hk.ctrl_undo,
            HotkeySlot::CtrlRedo => hk.ctrl_redo,
            HotkeySlot::CtrlCopy => hk.ctrl_copy,
            HotkeySlot::CtrlPaste => hk.ctrl_paste,
        }
    }

    fn set_hotkey_for_slot(&mut self, slot: HotkeySlot, key: BindableKey) {
        let hk = &mut self.config.hotkeys;
        match slot {
            HotkeySlot::DrawTool => hk.draw_tool = key,
            HotkeySlot::SelectTool => hk.select_tool = key,
            HotkeySlot::PanTool => hk.pan_tool = key,
            HotkeySlot::AutoLabelFrame => hk.auto_label_frame = key,
            HotkeySlot::ConfirmBox => hk.confirm_box = key,
            HotkeySlot::DeleteBox => hk.delete_box = key,
            HotkeySlot::PrevFrame => hk.prev_frame = key,
            HotkeySlot::NextFrame => hk.next_frame = key,
            HotkeySlot::ReviewAndNext => hk.review_and_next = key,
            HotkeySlot::CopyPrevFrame => hk.copy_prev_frame = key,
            HotkeySlot::PeekRawHold => hk.peek_raw_hold = key,
            HotkeySlot::FitView => hk.fit_view = key,
            HotkeySlot::SearchClass => hk.search_class = key,
            HotkeySlot::ToggleLabels => hk.toggle_labels = key,
            HotkeySlot::ToggleSpotlight => hk.toggle_spotlight = key,
            HotkeySlot::ToggleTheme => hk.toggle_theme = key,
            HotkeySlot::CtrlSave => hk.ctrl_save = key,
            HotkeySlot::CtrlUndo => hk.ctrl_undo = key,
            HotkeySlot::CtrlRedo => hk.ctrl_redo = key,
            HotkeySlot::CtrlCopy => hk.ctrl_copy = key,
            HotkeySlot::CtrlPaste => hk.ctrl_paste = key,
        }
    }

    fn apply_hotkey_rebind(&mut self, target_slot: HotkeySlot, new_key: BindableKey) {
        let old_key = self.get_hotkey_for_slot(target_slot);
        if old_key == new_key {
            return;
        }

        const SINGLE_SLOTS: &[HotkeySlot] = &[
            HotkeySlot::DrawTool,
            HotkeySlot::SelectTool,
            HotkeySlot::PanTool,
            HotkeySlot::AutoLabelFrame,
            HotkeySlot::ConfirmBox,
            HotkeySlot::DeleteBox,
            HotkeySlot::PrevFrame,
            HotkeySlot::NextFrame,
            HotkeySlot::ReviewAndNext,
            HotkeySlot::CopyPrevFrame,
            HotkeySlot::PeekRawHold,
            HotkeySlot::FitView,
            HotkeySlot::SearchClass,
            HotkeySlot::ToggleLabels,
            HotkeySlot::ToggleSpotlight,
            HotkeySlot::ToggleTheme,
        ];
        const CTRL_SLOTS: &[HotkeySlot] = &[
            HotkeySlot::CtrlSave,
            HotkeySlot::CtrlUndo,
            HotkeySlot::CtrlRedo,
            HotkeySlot::CtrlCopy,
            HotkeySlot::CtrlPaste,
        ];

        let peer_group = if CTRL_SLOTS.contains(&target_slot) {
            CTRL_SLOTS
        } else {
            SINGLE_SLOTS
        };

        for &peer in peer_group {
            if peer != target_slot && self.get_hotkey_for_slot(peer) == new_key {
                self.set_hotkey_for_slot(peer, old_key);
            }
        }
        self.set_hotkey_for_slot(target_slot, new_key);
        let _ = self.config.save();
    }

    fn render_hotkeys_modal(&mut self, ctx: &Context) {
        if !self.show_hotkeys_modal {
            return;
        }
        let t = self.theme();
        let screen = ctx.screen_rect();

        egui::Area::new(Id::new("lrs_hotkeys_backdrop"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(rect, Rounding::ZERO, Color32::from_black_alpha(115));
            });

        let mut open = self.show_hotkeys_modal;
        let mut reset_defaults = false;

        let rows: &[(HotkeySlot, &str, bool)] = &[
            (HotkeySlot::DrawTool, "Draw Bounding Box Tool", false),
            (HotkeySlot::SelectTool, "Select / Edit Box Tool", false),
            (HotkeySlot::PanTool, "Pan / Hand Tool", false),
            (HotkeySlot::AutoLabelFrame, "Auto Label Current Frame (YOLO)", false),
            (HotkeySlot::ConfirmBox, "Confirm Selected Box & Deselect", false),
            (HotkeySlot::DeleteBox, "Delete Selected Box", false),
            (HotkeySlot::PrevFrame, "Previous Frame (Left Arrow also works)", false),
            (HotkeySlot::NextFrame, "Next Frame (Right Arrow also works)", false),
            (HotkeySlot::ReviewAndNext, "Mark Reviewed & Next Frame", false),
            (HotkeySlot::CopyPrevFrame, "Copy Boxes from Previous Frame", false),
            (HotkeySlot::PeekRawHold, "Hold to Hide All Boxes (Peek Raw Image)", false),
            (HotkeySlot::FitView, "Reset Zoom & Pan to Fit", false),
            (HotkeySlot::SearchClass, "Quick Search Class (>9 classes)", false),
            (HotkeySlot::ToggleLabels, "Toggle Show All Labels", false),
            (HotkeySlot::ToggleSpotlight, "Toggle Spotlight Focus", false),
            (HotkeySlot::ToggleTheme, "Toggle Dark / Light Mode", false),
            (HotkeySlot::CtrlSave, "Save All Progress", true),
            (HotkeySlot::CtrlUndo, "Undo Last Box Action", true),
            (HotkeySlot::CtrlRedo, "Redo Undone Action", true),
            (HotkeySlot::CtrlCopy, "Copy Selected Box / Frame", true),
            (HotkeySlot::CtrlPaste, "Paste Box(es)", true),
        ];

        let win_resp = egui::Window::new("Settings — Customize Keyboard Shortcuts")
            .collapsible(false)
            .resizable(true)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .default_size(Vec2::new(490.0, 490.0))
            .frame(
                egui::Frame::window(&ctx.style())
                    .fill(t.bg_panel)
                    .rounding(Rounding::same(10.0))
                    .stroke(Stroke::new(1.0_f32, t.border))
                    .inner_margin(Margin::same(16.0)),
            )
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(
                        "Click any shortcut button, then press a new key to rebind (keys 1-9 are reserved for classes 1-9).",
                    )
                    .size(11.8)
                    .color(t.text_muted),
                );
                ui.add_space(8.0);

                ScrollArea::vertical()
                    .id_salt("lrs_hotkeys_scroll")
                    .max_height(370.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for &(slot, desc, is_ctrl) in rows {
                            let is_listening = self.rebinding_slot == Some(slot);
                            let cur_key = self.get_hotkey_for_slot(slot);
                            let key_str = if is_listening {
                                "Press key... [Esc]".to_string()
                            } else if is_ctrl {
                                format!("Ctrl + {}", cur_key.label())
                            } else {
                                cur_key.label().to_string()
                            };

                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(desc).size(12.5).color(t.text_primary),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let btn = egui::Button::new(
                                        RichText::new(key_str)
                                            .monospace()
                                            .strong()
                                            .size(12.0)
                                            .color(if is_listening {
                                                Color32::WHITE
                                            } else {
                                                t.purple
                                            }),
                                    )
                                    .fill(if is_listening {
                                        t.purple
                                    } else {
                                        t.purple_soft
                                    })
                                    .stroke(Stroke::new(1.0_f32, t.purple_border))
                                    .rounding(Rounding::same(6.0))
                                    .min_size(Vec2::new(128.0, 26.0));

                                    if ui.add(btn).clicked() {
                                        self.rebinding_slot = if is_listening {
                                            None
                                        } else {
                                            Some(slot)
                                        };
                                    }
                                });
                            });
                            ui.add_space(3.0);
                        }
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .button("Reset to Defaults")
                        .on_hover_text("Restore all default keyboard shortcuts")
                        .clicked()
                    {
                        reset_defaults = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Done").strong().color(Color32::WHITE),
                                )
                                .fill(t.green_solid)
                                .min_size(Vec2::new(80.0, 30.0)),
                            )
                            .clicked()
                        {
                            self.show_hotkeys_modal = false;
                            self.rebinding_slot = None;
                        }
                    });
                });
            });

        if let Some(ir) = win_resp {
            ctx.move_to_top(ir.response.layer_id);
        }
        if !open {
            self.show_hotkeys_modal = false;
            self.rebinding_slot = None;
        }
        if reset_defaults {
            self.config.hotkeys = HotkeyBindings::default();
            self.rebinding_slot = None;
            let _ = self.config.save();
        }
    }
}

impl eframe::App for LabelRsApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        if self.applied_dark_mode != Some(self.config.dark_mode) {
            apply_theme_visuals(ctx, self.config.dark_mode);
            self.applied_dark_mode = Some(self.config.dark_mode);
        }

        self.poll_decoded_images(ctx);
        self.poll_yolo_events();
        self.handle_drag_and_drop(ctx);
        self.handle_keyboard_shortcuts(ctx);

        self.render_top_header(ctx);
        self.render_bottom_bar(ctx);
        self.render_left_sidebar(ctx);
        self.render_right_tool_rail(ctx);
        self.render_center_canvas(ctx);
        self.render_class_manager_modal(ctx);
        self.render_auto_label_modal(ctx);
        self.render_hotkeys_modal(ctx);
        self.render_export_modal(ctx);
        self.render_drop_hover_overlay(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.config.save();
        if !self.entries.is_empty() {
            let _ = save_workspace_progress(
                self.dataset_root.as_deref(),
                &mut self.entries,
                &self.classes,
                self.current_idx,
                true,
            );
        }
    }
}

fn apply_theme_visuals(ctx: &Context, dark_mode: bool) {
    let t = ThemePalette::get(dark_mode);
    let mut visuals = if dark_mode {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    visuals.window_fill = t.bg_panel;
    visuals.panel_fill = t.bg_panel;
    visuals.extreme_bg_color = t.bg_pill;
    visuals.faint_bg_color = t.bg_canvas;
    visuals.widgets.noninteractive.bg_fill = t.bg_panel;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, t.text_primary);
    visuals.widgets.inactive.bg_fill = t.bg_pill;
    visuals.widgets.inactive.weak_bg_fill = t.bg_pill;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, t.text_primary);
    visuals.widgets.hovered.bg_fill = t.bg_hover;
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, t.text_primary);
    visuals.widgets.active.bg_fill = t.purple_soft;
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, t.purple);
    visuals.selection.bg_fill = t.purple_soft;
    visuals.selection.stroke = Stroke::new(1.0_f32, t.purple);
    ctx.set_visuals(visuals);
}

fn tool_rail_button(
    ui: &mut Ui,
    t: &ThemePalette,
    active: bool,
    enabled: bool,
    tooltip: &str,
    draw_icon: impl FnOnce(&Painter, Rect, Color32),
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::click());
    let hovered = enabled && resp.hovered();

    let (bg, fg, border) = if !enabled {
        (t.bg_panel, t.border, Stroke::NONE)
    } else if active {
        (t.purple, Color32::WHITE, Stroke::NONE)
    } else if hovered {
        (t.purple_soft, t.purple, Stroke::new(1.0_f32, t.purple_border))
    } else {
        (t.bg_panel, t.text_primary, Stroke::new(1.0_f32, t.border))
    };

    let painter = ui.painter();
    painter.rect(rect, Rounding::same(7.0), bg, border);
    draw_icon(painter, rect.shrink(8.0), fg);

    let clicked = enabled && resp.clicked();
    let _ = resp.on_hover_text(tooltip);
    clicked
}

fn draw_cursor_icon(p: &Painter, r: Rect, c: Color32) {
    let pts = [
        Pos2::new(r.left() + 3.0, r.top() + 1.0),
        Pos2::new(r.left() + 3.0, r.bottom() - 2.0),
        Pos2::new(r.left() + 7.5, r.bottom() - 6.0),
        Pos2::new(r.right() - 2.0, r.bottom() - 6.5),
        Pos2::new(r.left() + 3.0, r.top() + 1.0),
    ];
    for w in pts.windows(2) {
        p.line_segment([w[0], w[1]], Stroke::new(1.6_f32, c));
    }
}

fn draw_bbox_icon(p: &Painter, r: Rect, c: Color32) {
    let inner = r.shrink(2.0);
    p.rect_stroke(inner, Rounding::ZERO, Stroke::new(1.6_f32, c));
    for corner in [
        inner.left_top(),
        inner.right_top(),
        inner.left_bottom(),
        inner.right_bottom(),
    ] {
        p.rect_filled(
            Rect::from_center_size(corner, Vec2::splat(4.0)),
            Rounding::ZERO,
            c,
        );
    }
}

fn draw_pan_arrows_icon(p: &Painter, r: Rect, c: Color32) {
    let s = Stroke::new(1.6_f32, c);
    let m = r.center();
    p.line_segment([Pos2::new(r.left() + 1.0, m.y), Pos2::new(r.right() - 1.0, m.y)], s);
    p.line_segment([Pos2::new(m.x, r.top() + 1.0), Pos2::new(m.x, r.bottom() - 1.0)], s);
    let a = 2.6;
    p.line_segment([Pos2::new(r.left() + 1.0, m.y), Pos2::new(r.left() + 1.0 + a, m.y - a)], s);
    p.line_segment([Pos2::new(r.left() + 1.0, m.y), Pos2::new(r.left() + 1.0 + a, m.y + a)], s);
    p.line_segment([Pos2::new(r.right() - 1.0, m.y), Pos2::new(r.right() - 1.0 - a, m.y - a)], s);
    p.line_segment([Pos2::new(r.right() - 1.0, m.y), Pos2::new(r.right() - 1.0 - a, m.y + a)], s);
    p.line_segment([Pos2::new(m.x, r.top() + 1.0), Pos2::new(m.x - a, r.top() + 1.0 + a)], s);
    p.line_segment([Pos2::new(m.x, r.top() + 1.0), Pos2::new(m.x + a, r.top() + 1.0 + a)], s);
    p.line_segment([Pos2::new(m.x, r.bottom() - 1.0), Pos2::new(m.x - a, r.bottom() - 1.0 - a)], s);
    p.line_segment([Pos2::new(m.x, r.bottom() - 1.0), Pos2::new(m.x + a, r.bottom() - 1.0 - a)], s);
}

fn draw_plus_icon(p: &Painter, r: Rect, c: Color32) {
    let m = r.center();
    p.line_segment(
        [Pos2::new(r.left() + 2.0, m.y), Pos2::new(r.right() - 2.0, m.y)],
        Stroke::new(1.8_f32, c),
    );
    p.line_segment(
        [Pos2::new(m.x, r.top() + 2.0), Pos2::new(m.x, r.bottom() - 2.0)],
        Stroke::new(1.8_f32, c),
    );
}

fn draw_minus_icon(p: &Painter, r: Rect, c: Color32) {
    let m = r.center();
    p.line_segment(
        [Pos2::new(r.left() + 2.0, m.y), Pos2::new(r.right() - 2.0, m.y)],
        Stroke::new(1.8_f32, c),
    );
}

fn draw_fit_icon(p: &Painter, r: Rect, c: Color32) {
    let s = Stroke::new(1.6_f32, c);
    let d = 5.0;
    p.line_segment([r.left_top(), Pos2::new(r.left() + d, r.top())], s);
    p.line_segment([r.left_top(), Pos2::new(r.left(), r.top() + d)], s);
    p.line_segment([r.right_top(), Pos2::new(r.right() - d, r.top())], s);
    p.line_segment([r.right_top(), Pos2::new(r.right(), r.top() + d)], s);
    p.line_segment([r.left_bottom(), Pos2::new(r.left() + d, r.bottom())], s);
    p.line_segment([r.left_bottom(), Pos2::new(r.left(), r.bottom() - d)], s);
    p.line_segment([r.right_bottom(), Pos2::new(r.right() - d, r.bottom())], s);
    p.line_segment([r.right_bottom(), Pos2::new(r.right(), r.bottom() - d)], s);
}

fn draw_lock_icon(p: &Painter, r: Rect, c: Color32) {
    let s = Stroke::new(1.5_f32, c);
    let body = Rect::from_min_max(
        Pos2::new(r.left() + 2.0, r.center().y - 1.0),
        Pos2::new(r.right() - 2.0, r.bottom() - 1.0),
    );
    p.rect_stroke(body, Rounding::same(2.0), s);
    let shackle_top = r.top() + 1.5;
    p.line_segment(
        [
            Pos2::new(r.center().x - 4.0, body.top()),
            Pos2::new(r.center().x - 4.0, shackle_top + 2.0),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(r.center().x + 4.0, body.top()),
            Pos2::new(r.center().x + 4.0, shackle_top + 2.0),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(r.center().x - 4.0, shackle_top + 2.0),
            Pos2::new(r.center().x + 4.0, shackle_top + 2.0),
        ],
        s,
    );
}

fn draw_label_icon(p: &Painter, r: Rect, c: Color32) {
    let tag = Rect::from_min_max(
        Pos2::new(r.left() + 1.0, r.top() + 3.0),
        Pos2::new(r.right() - 1.0, r.bottom() - 3.0),
    );
    p.rect_stroke(tag, Rounding::same(2.5), Stroke::new(1.5_f32, c));
    p.circle_filled(Pos2::new(tag.left() + 4.5, tag.center().y), 1.6, c);
    p.line_segment(
        [
            Pos2::new(tag.left() + 8.5, tag.center().y),
            Pos2::new(tag.right() - 3.5, tag.center().y),
        ],
        Stroke::new(1.5_f32, c),
    );
}

fn draw_spotlight_icon(p: &Painter, r: Rect, c: Color32) {
    p.circle_stroke(r.center(), r.width() * 0.34, Stroke::new(1.5_f32, c));
    p.circle_filled(r.center(), 2.2, c);
}

fn draw_undo_icon(p: &Painter, r: Rect, c: Color32) {
    let s = Stroke::new(1.6_f32, c);
    let y_top = r.top() + 5.0;
    let y_bot = r.bottom() - 4.0;
    p.line_segment([Pos2::new(r.left() + 2.0, y_top), Pos2::new(r.right() - 3.0, y_top)], s);
    p.line_segment([Pos2::new(r.right() - 3.0, y_top), Pos2::new(r.right() - 3.0, y_bot)], s);
    p.line_segment([Pos2::new(r.right() - 3.0, y_bot), Pos2::new(r.center().x - 2.0, y_bot)], s);
    p.line_segment([Pos2::new(r.left() + 2.0, y_top), Pos2::new(r.left() + 6.0, y_top - 3.5)], s);
    p.line_segment([Pos2::new(r.left() + 2.0, y_top), Pos2::new(r.left() + 6.0, y_top + 3.5)], s);
}

fn draw_redo_icon(p: &Painter, r: Rect, c: Color32) {
    let s = Stroke::new(1.6_f32, c);
    let y_top = r.top() + 5.0;
    let y_bot = r.bottom() - 4.0;
    p.line_segment([Pos2::new(r.left() + 3.0, y_top), Pos2::new(r.right() - 2.0, y_top)], s);
    p.line_segment([Pos2::new(r.left() + 3.0, y_top), Pos2::new(r.left() + 3.0, y_bot)], s);
    p.line_segment([Pos2::new(r.left() + 3.0, y_bot), Pos2::new(r.center().x + 2.0, y_bot)], s);
    p.line_segment([Pos2::new(r.right() - 2.0, y_top), Pos2::new(r.right() - 6.0, y_top - 3.5)], s);
    p.line_segment([Pos2::new(r.right() - 2.0, y_top), Pos2::new(r.right() - 6.0, y_top + 3.5)], s);
}

fn draw_check_icon(p: &Painter, r: Rect, c: Color32) {
    let s = Stroke::new(1.9_f32, c);
    let p1 = Pos2::new(r.left() + 2.0, r.center().y + 1.0);
    let p2 = Pos2::new(r.center().x - 1.0, r.bottom() - 3.0);
    let p3 = Pos2::new(r.right() - 1.5, r.top() + 3.0);
    p.line_segment([p1, p2], s);
    p.line_segment([p2, p3], s);
}

fn draw_trash_icon(p: &Painter, r: Rect, c: Color32) {
    let s = Stroke::new(1.5_f32, c);
    let lid_y = r.top() + 3.5;
    p.line_segment([Pos2::new(r.left() + 1.5, lid_y), Pos2::new(r.right() - 1.5, lid_y)], s);
    p.line_segment(
        [
            Pos2::new(r.center().x - 2.5, r.top() + 1.0),
            Pos2::new(r.center().x + 2.5, r.top() + 1.0),
        ],
        s,
    );
    let bin = Rect::from_min_max(
        Pos2::new(r.left() + 3.5, lid_y + 1.0),
        Pos2::new(r.right() - 3.5, r.bottom() - 1.0),
    );
    p.rect_stroke(bin, Rounding::same(1.5), s);
}

fn draw_eye_icon(p: &Painter, center: Pos2, visible: bool, c: Color32) {
    let s = Stroke::new(1.3_f32, c);
    p.circle_stroke(center, 4.5, s);
    if visible {
        p.circle_filled(center, 1.8, c);
    } else {
        p.line_segment(
            [center + Vec2::new(-5.5, 5.5), center + Vec2::new(5.5, -5.5)],
            s,
        );
    }
}

fn draw_dashed_line(
    painter: &Painter,
    start: Pos2,
    end: Pos2,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
    shadow_stroke: Stroke,
) {
    let delta = end - start;
    let total_len = delta.length();
    if total_len < 1.0 {
        return;
    }
    let dir = delta / total_len;
    let step = dash_len + gap_len;
    let mut dist = 0.0;
    while dist < total_len {
        let seg_end = (dist + dash_len).min(total_len);
        let a = start + dir * dist;
        let b = start + dir * seg_end;
        painter.line_segment(
            [a + Vec2::new(1.0, 1.0), b + Vec2::new(1.0, 1.0)],
            shadow_stroke,
        );
        painter.line_segment([a, b], stroke);
        dist += step;
    }
}

fn current_hms_string() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let local_secs = (secs + 7 * 3600) % 86400;
    let hh = local_secs / 3600;
    let mm = (local_secs % 3600) / 60;
    let ss = local_secs % 60;
    format!("{hh:02}:{mm:02}:{ss:02}")
}

#[inline]
fn screen_to_raw_norm(pos: Pos2, image_rect: Rect) -> (f32, f32) {
    let w = image_rect.width().max(1.0);
    let h = image_rect.height().max(1.0);
    (
        (pos.x - image_rect.min.x) / w,
        (pos.y - image_rect.min.y) / h,
    )
}

#[inline]
fn norm_to_screen(norm: (f32, f32), image_rect: Rect) -> Pos2 {
    Pos2::new(
        image_rect.min.x + norm.0 * image_rect.width(),
        image_rect.min.y + norm.1 * image_rect.height(),
    )
}

fn hit_test_resize_handles(box_rect: Rect, pointer: Pos2) -> Option<ResizeHandle> {
    let mut best: Option<(ResizeHandle, f32)> = None;
    for handle in ResizeHandle::ALL {
        let dist = handle.position(box_rect).distance(pointer);
        if dist <= HANDLE_HIT_RADIUS {
            match best {
                Some((_, best_dist)) if dist >= best_dist => {}
                _ => best = Some((handle, dist)),
            }
        }
    }
    best.map(|(h, _)| h)
}

fn hit_test_smallest_visible_box(
    boxes: &[BBox],
    visible_ids: &HashSet<u32>,
    image_rect: Rect,
    pointer: Pos2,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (idx, bbox) in boxes.iter().enumerate() {
        if !visible_ids.contains(&bbox.class_id) {
            continue;
        }
        let rect = bbox.to_screen_rect(image_rect).expand(2.5);
        if rect.contains(pointer) {
            let area = bbox.area_norm();
            match best {
                Some((_, best_area)) if area >= best_area => {}
                _ => best = Some((idx, area)),
            }
        }
    }
    best.map(|(idx, _)| idx)
}

fn truncate_filename(name: &str, max_chars: usize) -> String {
    let max_chars = max_chars.max(10);
    let char_count = name.chars().count();
    if char_count <= max_chars {
        return name.to_string();
    }
    let keep_start = (max_chars.saturating_sub(3)) / 2;
    let keep_end = max_chars.saturating_sub(3).saturating_sub(keep_start);
    let prefix: String = name.chars().take(keep_start).collect();
    let suffix: String = name
        .chars()
        .rev()
        .take(keep_end)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{prefix}...{suffix}")
}
