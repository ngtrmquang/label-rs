# label-rs

Fast, lightweight native desktop YOLO bounding-box labeling & review studio written in **Rust** (`egui` + `eframe`), with a **Dynamic Class Manager**, **1-Click Presets**, **Video Frame Propagation**, and strict **Roboflow / Ultralytics YOLOv8–YOLOv11** import & export compatibility.

## Highlights
- **Dynamic Class Manager:** Add, rename, delete, recolor, reorder, or change/swap class IDs (automatically updates all boxes across all loaded frames).
- **Auto Shortcuts & Quick Search (`>9` classes):** Automatically binds `1`–`9` to the top 9 classes, plus instant class search (`/` -> type -> `Enter`) for large schemas like `COCO-80`.
- **1-Click Built-in & Custom Presets:** Switch instantly between **Futsal (3)**, **Football 7v7 (4)**, **Traffic (8)**, **COCO-80 (80)**, or save your own custom presets.
- **High-Speed Video Frame Labeling:**
  - **Undo & Redo:** `Ctrl + Z` and `Ctrl + Y` / `Ctrl + Shift + Z`
  - **Copy & Paste Boxes:** `Ctrl + C` (selected box, or entire frame if none selected) and `Ctrl + V` (pastes at exact coordinates on next frames)
  - **Copy from Previous Frame:** 1-click **`Copy Prev [B]`** button or press `B`
  - **Raw Image Peek:** Hold **`Tab`** (or toggle the Eye button on the right tool rail) to hide all boxes temporarily and inspect the raw frame for missed small objects
  - **Quick Confirm:** Press **`Enter`** (or click **`OK [Enter]`** on the floating mini-bar) to confirm & deselect after drawing or resizing
- **OS-Level Persistent Settings:** Global settings (`dark_mode`, `touchpad_pan`, `Recent Projects`, `Custom Presets`) are stored in the OS config folder (`%APPDATA%\label-rs\config.json` on Windows, `~/.config/label-rs/config.json` on Linux, `~/Library/Application Support/label-rs/config.json` on macOS).
- **Crash-Safe Dual Auto-Save (`Ctrl + S`):** Atomically saves project workspace state (`.label_rs_workspace.json`) alongside live YOLO `.txt` label files under `labels/`.
