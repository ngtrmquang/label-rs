#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod config;
mod io;
mod model;
mod presets;
mod yolo_infer;

use std::path::PathBuf;
use std::sync::Arc;

use app::LabelRsApp;

const APP_ICON_PNG: &[u8] = include_bytes!("../assets/icon_256.png");

fn load_window_icon() -> Option<egui::IconData> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?.into_rgba8();
    let (width, height) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

fn main() -> eframe::Result<()> {
    let initial_paths: Vec<PathBuf> = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .collect();

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("label-rs — Fast Native YOLO Bounding-Box Studio")
        .with_inner_size([1500.0, 920.0])
        .with_min_inner_size([1060.0, 680.0])
        .with_drag_and_drop(true);

    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "label-rs",
        native_options,
        Box::new(move |cc| Ok(Box::new(LabelRsApp::new(cc, initial_paths)))),
    )
}
