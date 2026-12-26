# Futsal Annotator

Lightweight, fast native desktop bounding-box annotation and review tool written in **Rust** (`egui` + `eframe`), designed for **Futsal YOLO datasets** with full **Roboflow YOLOv8 / YOLOv11** import & export compatibility.

## Classes (Fixed Roboflow Schema)

| ID | Class | Shortcut | Color |
| :-: | :--- | :-: | :--- |
| `0` | `ball` | `1` | Lime-Yellow (`#CCFF00`) |
| `1` | `goalkeeper` | `2` | Crimson (`#E6005C`) |
| `2` | `player` | `3` | Magenta (`#D900FF`) |

## Features
- **Roboflow-style UI with Light & Dark Mode (`T`):** Clean `Annotations` (`Classes` | `Layers`) + `Frames` sidebar, spotlight focus (`H`), dashed crosshairs, and slim right vector tool rail.
- **Fast 1080p/4K Frame Inspection:** Background multi-threaded image prefetcher + 512 MB LRU GPU texture cache for instant frame switching.
- **Laptop Touchpad & Mouse Friendly:**
  - Pinch-to-zoom (`Ctrl + Scroll`) + 2-finger touchpad pan in 4 directions (`Touchpad: 2-Finger Pan` toggleable with `Mouse: Wheel Zoom`).
  - Interactive horizontal & vertical scrollbars when zoomed in, plus Hand/Pan tool (`P`) for 1-finger dragging.
- **Quick Confirm Workflow:** Draw or adjust box edges, then press **`Enter`** (or click **`OK [Enter]`** on the floating bar) to confirm and exit selection cleanly.
- **Crash-Safe Dual Auto-Save (`Ctrl + S`):** Automatically persists both `.futsal_workspace.json` (review badges, active frame, preferences) and live YOLO `.txt` label files under `labels/`.
- **Strict Roboflow Export:** One-click **Export for Roboflow** (`All images` or `Reviewed only`) generating `images/`, `labels/` (6-decimal normalized `[0.0, 1.0]` `.txt`, including empty `.txt` for 0-object frames), and root `data.yaml` (`nc: 3`, `names: ['ball', 'goalkeeper', 'player']`).

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `1` / `2` / `3` | Assign class (`ball`, `goalkeeper`, `player`) to selected box, or set active draw class |
| `W` / `V` / `P` | Draw Box / Select & Edit / Pan (Hand) tool |
| `Enter` / `Esc` | Confirm selected box & deselect / Cancel active action |
| `Delete` / `Backspace` | Delete selected box |
| `Ctrl + Z` | Undo last box action on current frame |
| `Ctrl + S` | Save all progress (`.futsal_workspace.json` + YOLO `.txt` labels) |
| `A` / `D` or `←` / `→` | Previous / Next frame |
| `R` | Mark frame as **Reviewed** and jump to next unreviewed frame |
| `F` / `0` | Reset zoom & pan to fit frame |
| `L` / `H` / `T` | Toggle All Labels / Spotlight Focus / Dark-Light Mode |

## Download / Build

### Pre-built Windows Binary
Download `futsal-annotator.exe` from the [Releases](../../releases) page and run it directly — no installation or runtime required.

### Build from Source (Rust)
```powershell
cargo build --release
# Output: target\release\futsal-annotator.exe
```
