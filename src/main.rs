#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod io;
mod model;

use std::path::PathBuf;

use app::FutsalAnnotatorApp;

fn main() -> eframe::Result<()> {
    let initial_paths: Vec<PathBuf> = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .collect();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Futsal Annotator — Roboflow-Compatible YOLO Labeler")
            .with_inner_size([1480.0, 900.0])
            .with_min_inner_size([1024.0, 660.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "futsal-annotator",
        native_options,
        Box::new(move |cc| Ok(Box::new(FutsalAnnotatorApp::new(cc, initial_paths)))),
    )
}
