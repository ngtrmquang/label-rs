<div align="center">

<img src="assets/logo.png" width="88" height="88" alt="label-rs logo">

# label-rs

A lightweight, blazing-fast native desktop YOLO bounding-box annotation and review studio, written 100% in **Rust**.

Label, inspect, and review image datasets and consecutive video frames with full **Roboflow** & **Ultralytics YOLOv8 / YOLOv11** compatibility.

[![License](https://img.shields.io/github/license/ngtrmquang/label-rs?color=f0f0f0&labelColor=555555)](https://github.com/ngtrmquang/label-rs/blob/main/LICENSE) [![Release](https://img.shields.io/github/v/release/ngtrmquang/label-rs?color=f0f0f0&labelColor=555555)](https://github.com/ngtrmquang/label-rs/releases)

</div>

---

## Why label-rs?

Web-based annotation tools lag on 1080p/4K frames and require constant uploading, while older desktop tools feel clunky and slow. **label-rs** brings a modern, Roboflow-inspired studio straight to your Windows desktop with native GPU performance.

- **Single lightweight executable** — built with pure Rust (`egui` / `eframe` + `tract-onnx`), ~17.9 MB standalone binary on Windows with built-in YOLO ONNX inference, no Electron, no Python runtime, no external `.dll` bloat
- **Instant 1080p / 4K frame switching** — multi-threaded background neighbor prefetching with a 512 MB LRU GPU texture cache so navigating frames feels instantaneous
- **Built for real datasets** — supports any custom YOLO class schema with 1-click presets, live auto-save, and direct Roboflow / Ultralytics export
- **Laptop & desktop friendly** — full touchpad 2-finger pan, pinch-to-zoom, interactive zoom scrollbars, and 1-finger Hand tool

## Features

### Dynamic Class Manager & Presets

- **Full CRUD Class Editor** — add, rename, delete, recolor (live RGB color picker), reorder (`Up` / `Dn`), or change/swap class IDs directly inside the app
- **Automatic Dataset Synchronization** — changing, swapping, or compacting (`0..N-1`) class IDs automatically updates all bounding boxes across every loaded frame
- **Auto Shortcuts (`1`–`9`) & Quick Search (`/`)** — first 9 classes bind automatically to keys `1`–`9`, with an instant quick-find box (`/` → type → `Enter`) for large schemas with >9 classes (such as `COCO-80`)
- **1-Click Built-in & Custom Presets** — switch instantly between **Futsal (4 classes: `ball`, `goalkeeper`, `player`, `referee` — default)**, **Football 7v7 / 11v11 (4)**, **Traffic / Street (8)**, **COCO-80 (80)**, or save your own reusable presets
- **Auto `data.yaml` Detection** — automatically loads class names from an existing `data.yaml` when opening a dataset folder, and preserves any unknown class IDs found in `.txt` files

### Fast Labeling & Video Frame Workflow

- **Smooth Zoom & Pan** — cursor-anchored zoom (`15%`–`4000%`) with crisp nearest-neighbor pixel magnification for tiny objects, interactive horizontal/vertical scrollbars, **2-finger touchpad pan**, pinch-to-zoom, and a dedicated **Pan / Hand tool (`P`)**
- **Overlap-Aware Selection & 8-Way Resize** — clicking overlapping boxes automatically selects the smallest box first; drag interior to move or drag 8 handles to resize
- **Floating Confirm Bar (`Enter`)** — adjust a newly drawn box, switch its class, copy, delete, or click **OK [Enter]** (or press `Enter`) to confirm and exit selection cleanly
- **Undo & Redo** — full per-frame history (`Ctrl + Z` / `Ctrl + Y` / `Ctrl + Shift + Z`)
- **Copy / Paste & Video Propagation** — copy a selected box or an entire frame (`Ctrl + C` / `Ctrl + V`), or click **Copy Prev [B]** to copy all boxes from the previous frame in one click
- **Raw Image Peek (`Hold Tab`)** — hold `Tab` (or toggle the Eye icon) to temporarily hide all boxes and inspect the raw frame for missed objects
- **Spotlight Focus (`H`) & Clean Labels (`L`)** — dims the area around the active box so small targets stand out clearly, with dashed full-canvas draw crosshairs

### Built-in YOLO `Auto Label` & Custom Hotkeys

- **Pure-Rust YOLO ONNX Auto-Labeling (`Auto Label` / `Q`)** — runs locally via `tract-onnx` **only when you click `Auto Label` or press its shortcut** (never auto-runs on open). Supports YOLOv8 / YOLOv10 / YOLOv11 `.onnx` models on the current frame, empty frames, or all frames with live progress and **Cancel**
- **Person & Ball Mode** — on standard COCO-80 `.onnx` models, automatically draws boxes for people (`player`) and balls (`ball`) with separate `Person Conf` and `Ball Conf` thresholds, plus **Merge** (keep manual boxes) or **Replace**
- **Customizable Keyboard Shortcuts (`Hotkeys`)** — rebind any of the 21 tool, navigation, and `Ctrl+` shortcuts directly in the in-app **Hotkeys** window (auto-swaps duplicates and persists to `%APPDATA%\label-rs\config.json`)

### Persistence & Roboflow Export

- **Crash-Safe Dual Save (`Ctrl + S`)** — every edit automatically saves both `.label_rs_workspace.json` (atomic write storing review badges, active frame, and class schema) and live YOLO `.txt` label files under `labels/`
- **OS-Level Settings & Recent Projects** — global preferences (`Dark / Light` mode, touchpad mode, display toggles, custom presets, and **Recent Projects**) are saved to `%APPDATA%\label-rs\config.json`
- **One-Click Roboflow / Ultralytics Export** — export **All images** or **Reviewed only** into `images/`, `labels/` (normalized 6-decimal `[0.0, 1.0]` `.txt`, including empty `.txt` files for 0-object background frames), and root `data.yaml`

## Screenshots

| Home (Dark) | Home (Light) |
|:-:|:-:|
| ![Home (Dark)](assets/screenshot_home.png) | ![Home (Light)](assets/screenshot_home_light.png) |

| Drawing Boxes & Crosshairs | Spotlight Focus & Confirm Bar |
|:-:|:-:|
| ![Drawing Boxes & Crosshairs](assets/screenshot_canvas_annotate.png) | ![Spotlight Focus & Confirm Bar](assets/screenshot_canvas_edit.png) |

| Dynamic Class Manager & Presets | Roboflow / YOLO Export |
|:-:|:-:|
| ![Dynamic Class Manager & Presets](assets/screenshot_class_manager.png) | ![Roboflow / YOLO Export](assets/screenshot_export.png) |

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `1` – `9` | Assign class to selected box, or set active drawing class |
| `/` | Quick-search classes (ideal for >9 classes like COCO-80) |
| `W` / `V` / `P` | Draw Box / Select & Edit / Pan (Hand) tool |
| `Q` | Run YOLO `Auto Label` on the current frame (manual trigger) |
| `Enter` / `Esc` | Confirm selected box & deselect / Cancel active action |
| `Delete` / `Backspace` | Delete selected bounding box |
| `Ctrl + Z` | Undo last box action on current frame |
| `Ctrl + Y` / `Ctrl + Shift + Z` | Redo undone action |
| `Ctrl + C` / `Ctrl + V` | Copy selected box (or full frame if none selected) / Paste |
| `B` | Copy all bounding boxes from the previous frame |
| `Hold Tab` | Temporarily hide all boxes to inspect the raw image |
| `A` / `D` or `←` / `→` | Previous / Next frame |
| `R` | Mark frame as **Reviewed** and jump to next unreviewed frame |
| `Ctrl + S` | Save all progress (`.label_rs_workspace.json` + YOLO `.txt` labels) |
| `F` / `0` | Reset zoom and pan to fit frame |
| `L` / `H` / `T` | Toggle All Labels / Spotlight Focus / Dark-Light Mode |

## Getting Started

### Download

Grab the latest Windows binary from [**Releases**](https://github.com/ngtrmquang/label-rs/releases):

| Platform | File |
|----------|------|
| Windows (x64) | `label-rs.exe` |

### First Launch

1. Download and run `label-rs.exe` — no installation required.
2. Click **Open Dataset Folder** (or drag-and-drop a folder, images, or `data.yaml` directly onto the window). Matching YOLO `.txt` labels load automatically from the same directory or a sibling `labels/` folder.
3. Pick a built-in **Preset** (`Futsal`, `Football 7v7`, `Traffic`, `COCO-80`) or click **Classes** to customize your own class list.
4. Draw or adjust bounding boxes, press `Enter` to confirm, and press `R` to mark frames **Reviewed** and advance to the next unreviewed frame.
5. Click **Export YOLO** to generate a Roboflow / Ultralytics upload-ready dataset folder (`images/`, `labels/`, `data.yaml`).

> [!TIP]
> Labeling consecutive video frames? Press `B` (**Copy Prev**) on each new frame to pull all bounding boxes from the previous frame, then nudge only the objects that moved.

## Troubleshooting

### Windows shows "Windows protected your PC" (SmartScreen)
Because `label-rs` is an unsigned open-source binary, Windows Defender SmartScreen may warn you on first launch:
1. Click **More info** → **Run anyway**.
2. Alternatively, right-click `label-rs.exe` → **Properties** → check **Unblock** at the bottom → **Apply** → **OK**.

### Touchpad scrolling zooms instead of panning (or vice versa)
- Click the mode pill in the bottom-left corner of the canvas to switch between **Touchpad: 2-Finger Pan** (2-finger swipe pans, pinch/`Ctrl + scroll` zooms) and **Mouse: Wheel Zoom** (scroll wheel zooms, drag scrollbars or hold `Space` / right-click / tool `P` to pan).

### Existing YOLO `.txt` labels show placeholder names (`class_0`, `class_1`, ...)
- Either place your dataset's `data.yaml` inside the dataset root folder before opening, or click **Classes → Import data.yaml...** (or pick a matching **Preset**) to apply real class names immediately.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | [Rust](https://www.rust-lang.org/) (Edition 2021) |
| GUI Framework | [egui / eframe](https://github.com/emilk/egui) (`glow`) |
| Image Decoding | [image](https://github.com/image-rs/image) (`zune-jpeg`, `png`) |
| YOLO ONNX Inference | [tract-onnx](https://github.com/sonos/tract) (100% pure Rust) |
| Native Dialogs | [rfd](https://github.com/PolyMeilex/rfd) |
| Serialization | [serde](https://serde.rs/) + [serde_json](https://github.com/serde-rs/json) |
| Windows Icon Resource | `build.rs` + `windres` (`.ico`) & `eframe` embedded PNG |

## Development

### Prerequisites

- [Rust toolchain](https://rustup.rs/) (stable)
- Windows 10/11 (x64)

### Setup

```powershell
# Clone the repository
git clone https://github.com/ngtrmquang/label-rs.git
cd label-rs

# Run unit tests
cargo test

# Run in development mode
cargo run

# Build optimized release binary
cargo build --release
```

The compiled executable will be located at `target\release\label-rs.exe`.

## Roadmap (In Progress)

- [x] **YOLO Auto-Labeling** — pure-Rust YOLOv8 / YOLOv10 / YOLOv11 (`.onnx`) inference with manual trigger (`Auto Label`), Person & Ball mode, and separate confidence thresholds
- [ ] **macOS & Linux Support** — native builds and pre-built release binaries for macOS and Linux

## Contributing

Contributions are welcome! Feel free to open an [issue](https://github.com/ngtrmquang/label-rs/issues) or submit a pull request.

## License

[MIT](LICENSE) &copy; [ngtrmquang](https://github.com/ngtrmquang)
