pub mod export;
pub mod yolo;

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::io::yolo::{
    find_matching_label_path, find_nearby_data_yaml, format_yolo_labels, load_and_verify_data_yaml,
    parse_yolo_label_file,
};
use crate::model::{DataYamlVerification, ImageEntry, SavedImageRecord, WorkspaceProgressFile};

/// Filename used to persist local workspace progress automatically inside the dataset root.
pub const WORKSPACE_SAVE_FILENAME: &str = ".futsal_workspace.json";

/// Result of importing a folder or dropped file selection.
pub struct LoadedDataset {
    pub root_dir: Option<PathBuf>,
    pub entries: Vec<ImageEntry>,
    pub data_yaml: Option<DataYamlVerification>,
    pub restored_count: usize,
    pub last_selected_key: Option<String>,
    pub saved_dark_mode: Option<bool>,
    pub saved_touchpad_pan: Option<bool>,
    pub skipped_label_lines: usize,
}

pub fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png")
}

pub fn is_yaml_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(ext.to_ascii_lowercase().as_str(), "yaml" | "yml")
}

/// Scans one or more folders / image files (plus optional `data.yaml`), matches YOLO `.txt` labels,
/// and merges any previously auto-saved `.futsal_workspace.json` state.
pub fn load_dataset_from_paths(paths: &[PathBuf]) -> Result<LoadedDataset, String> {
    if paths.is_empty() {
        return Err("No paths provided.".to_string());
    }

    let mut image_paths: Vec<PathBuf> = Vec::new();
    let mut explicit_yaml: Option<PathBuf> = None;
    let mut first_dir: Option<PathBuf> = None;

    for p in paths {
        if p.is_dir() {
            if first_dir.is_none() {
                first_dir = Some(p.clone());
            }
            collect_images_recursive(p, &mut image_paths);
        } else if p.is_file() {
            if is_supported_image(p) {
                if first_dir.is_none() {
                    first_dir = p.parent().map(Path::to_path_buf);
                }
                image_paths.push(p.clone());
            } else if is_yaml_file(p) && explicit_yaml.is_none() {
                explicit_yaml = Some(p.clone());
                if paths.len() == 1 {
                    if let Some(parent) = p.parent() {
                        first_dir = Some(parent.to_path_buf());
                        collect_images_recursive(parent, &mut image_paths);
                    }
                }
            }
        }
    }

    let mut seen = HashSet::new();
    image_paths.retain(|p| seen.insert(p.clone()));
    image_paths.sort_by(|a, b| {
        a.to_string_lossy()
            .to_ascii_lowercase()
            .cmp(&b.to_string_lossy().to_ascii_lowercase())
    });

    if image_paths.is_empty() {
        return Err("No supported images (.jpg, .jpeg, .png) found in selection.".to_string());
    }

    let root_dir = compute_common_root(&image_paths).or(first_dir);

    let yaml_path = explicit_yaml.or_else(|| root_dir.as_deref().and_then(find_nearby_data_yaml));
    let data_yaml = yaml_path
        .as_deref()
        .and_then(|yp| load_and_verify_data_yaml(yp).ok());

    let saved_ws = load_workspace_progress(root_dir.as_deref());

    let mut entries = Vec::with_capacity(image_paths.len());
    let mut restored_count = 0usize;
    let mut skipped_label_lines = 0usize;

    for img_path in image_paths {
        let file_name = img_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "image.jpg".to_string());

        let rel_key = make_relative_key(&img_path, root_dir.as_deref());
        let label_path = find_matching_label_path(&img_path);

        let (boxes, skipped) = match &label_path {
            Some(lp) => parse_yolo_label_file(lp, None).unwrap_or_else(|_| (Vec::new(), 0)),
            None => (Vec::new(), 0),
        };
        skipped_label_lines += skipped;

        let mut entry = ImageEntry::new(img_path, file_name, rel_key.clone(), label_path, boxes);

        if let Some(ws) = &saved_ws {
            if let Some(saved) = ws
                .images
                .get(&rel_key)
                .or_else(|| ws.images.get(&entry.file_name))
            {
                entry.status = saved.status;
                entry.boxes = saved.boxes.iter().filter_map(|b| b.sanitized()).collect();
                restored_count += 1;
            }
        }

        entries.push(entry);
    }

    let saved_dark_mode = saved_ws.as_ref().map(|ws| ws.dark_mode);
    let saved_touchpad_pan = saved_ws.as_ref().map(|ws| ws.touchpad_pan);
    let last_selected_key = saved_ws.and_then(|ws| ws.last_selected_key);

    Ok(LoadedDataset {
        root_dir,
        entries,
        data_yaml,
        restored_count,
        last_selected_key,
        saved_dark_mode,
        saved_touchpad_pan,
        skipped_label_lines,
    })
}

fn collect_images_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };

    let mut subdirs = Vec::new();
    for item in read_dir.flatten() {
        let path = item.path();
        let name = item.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            subdirs.push(path);
        } else if is_supported_image(&path) {
            out.push(path);
        }
    }

    subdirs.sort();
    for sub in subdirs {
        collect_images_recursive(&sub, out);
    }
}

fn compute_common_root(paths: &[PathBuf]) -> Option<PathBuf> {
    let first_parent = paths.first()?.parent()?.to_path_buf();
    let mut common = first_parent;
    for p in &paths[1..] {
        let Some(parent) = p.parent() else {
            continue;
        };
        while !parent.starts_with(&common) {
            if !common.pop() {
                return None;
            }
        }
    }
    Some(common)
}

fn make_relative_key(path: &Path, root_dir: Option<&Path>) -> String {
    if let Some(root) = root_dir {
        if let Ok(stripped) = path.strip_prefix(root) {
            return stripped.to_string_lossy().replace('\\', "/");
        }
    }
    path.file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string())
}

pub fn workspace_save_path(root_dir: Option<&Path>) -> PathBuf {
    match root_dir {
        Some(dir) => dir.join(WORKSPACE_SAVE_FILENAME),
        None => PathBuf::from(WORKSPACE_SAVE_FILENAME),
    }
}

pub fn load_workspace_progress(root_dir: Option<&Path>) -> Option<WorkspaceProgressFile> {
    let path = workspace_save_path(root_dir);
    let content = fs::read_to_string(path).ok()?;
    serde_json::from_str(&content).ok()
}

/// Resolves the target YOLO `.txt` path to write live label backups for `entry`.
fn resolve_target_label_path(entry: &ImageEntry, root_dir: Option<&Path>) -> PathBuf {
    if let Some(existing) = &entry.source_label_path {
        return existing.clone();
    }

    let stem = entry
        .image_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "frame".to_string());
    let txt_name = format!("{stem}.txt");

    // If image sits inside an `images/` or `frames/` folder, place `.txt` in sibling `labels/`
    if let Some(parent) = entry.image_path.parent() {
        let parent_name = parent
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if parent_name.eq_ignore_ascii_case("images") || parent_name.eq_ignore_ascii_case("frames")
        {
            if let Some(grandparent) = parent.parent() {
                return grandparent.join("labels").join(txt_name);
            }
        }
    }

    if let Some(root) = root_dir {
        return root.join("labels").join(txt_name);
    }

    entry.image_path.with_file_name(txt_name)
}

/// Saves a single frame's YOLO `.txt` label file immediately on disk so edits are backed up in real time.
pub fn sync_single_entry_yolo_label(
    entry: &mut ImageEntry,
    root_dir: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    // Write `.txt` if the frame has boxes, is reviewed, or already had a `.txt` file on disk
    if entry.boxes.is_empty() && !entry.status.is_reviewed() && entry.source_label_path.is_none() {
        return Ok(None);
    }

    let target_path = resolve_target_label_path(entry, root_dir);
    if let Some(parent) = target_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
    }

    let (formatted, _) = format_yolo_labels(&entry.boxes);
    fs::write(&target_path, formatted)
        .map_err(|e| format!("Failed writing {}: {e}", target_path.display()))?;
    entry.source_label_path = Some(target_path.clone());
    Ok(Some(target_path))
}

/// Crash-safe atomic save of `.futsal_workspace.json` AND optional full sync of all YOLO `.txt` files.
pub fn save_workspace_progress(
    root_dir: Option<&Path>,
    entries: &mut [ImageEntry],
    selected_idx: Option<usize>,
    dark_mode: bool,
    touchpad_pan: bool,
    sync_all_txt: bool,
) -> Result<(PathBuf, usize), String> {
    if entries.is_empty() {
        return Ok((workspace_save_path(root_dir), 0));
    }

    let mut written_txt = 0usize;
    if sync_all_txt {
        for entry in entries.iter_mut() {
            if sync_single_entry_yolo_label(entry, root_dir)?.is_some() {
                written_txt += 1;
            }
        }
    } else if let Some(sel) = selected_idx {
        if let Some(active_entry) = entries.get_mut(sel) {
            if sync_single_entry_yolo_label(active_entry, root_dir)?.is_some() {
                written_txt += 1;
            }
        }
    }

    let mut images = BTreeMap::new();
    for entry in entries.iter() {
        images.insert(
            entry.rel_key.clone(),
            SavedImageRecord {
                status: entry.status,
                boxes: entry.boxes.clone(),
            },
        );
    }

    let last_selected_key = selected_idx
        .and_then(|i| entries.get(i))
        .map(|e| e.rel_key.clone());

    let doc = WorkspaceProgressFile {
        version: 2,
        dataset_root: root_dir
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        last_selected_key,
        dark_mode,
        touchpad_pan,
        images,
    };

    let json = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("Failed serializing workspace state: {e}"))?;

    let final_path = workspace_save_path(root_dir);
    let tmp_path = final_path.with_extension("json.tmp");

    fs::write(&tmp_path, json)
        .map_err(|e| format!("Failed writing {}: {e}", tmp_path.display()))?;

    if fs::rename(&tmp_path, &final_path).is_err() {
        let _ = fs::remove_file(&final_path);
        fs::rename(&tmp_path, &final_path)
            .map_err(|e| format!("Failed finalizing {}: {e}", final_path.display()))?;
    }

    Ok((final_path, written_txt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::yolo::generate_roboflow_data_yaml;
    use crate::model::{BBox, DataYamlVerificationKind, FutsalClass, ReviewStatus};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn loads_parallel_labels_syncs_live_txt_and_restores_workspace_autosave() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("futsal_ws_test_{nonce}"));
        let imgs = root.join("images");
        let lbls = root.join("labels");
        fs::create_dir_all(&imgs).unwrap();
        fs::create_dir_all(&lbls).unwrap();

        fs::write(root.join("data.yaml"), generate_roboflow_data_yaml()).unwrap();
        fs::write(imgs.join("frame_001.jpg"), b"jpg1").unwrap();
        fs::write(imgs.join("frame_002.png"), b"png2").unwrap();
        fs::write(imgs.join("frame_003.jpeg"), b"jpg3").unwrap();

        fs::write(
            lbls.join("frame_001.txt"),
            "0 0.400000 0.600000 0.030000 0.040000\n2 0.500000 0.500000 0.120000 0.280000\n",
        )
        .unwrap();
        fs::write(lbls.join("frame_002.txt"), "").unwrap();

        let mut loaded = load_dataset_from_paths(std::slice::from_ref(&root)).unwrap();
        assert_eq!(loaded.entries.len(), 3);
        assert_eq!(loaded.entries[0].boxes.len(), 2);
        assert_eq!(loaded.entries[1].boxes.len(), 0);
        assert_eq!(loaded.entries[2].boxes.len(), 0);
        assert!(matches!(
            loaded.data_yaml.as_ref().unwrap().kind,
            DataYamlVerificationKind::ExactMatch
        ));

        loaded.entries[2].boxes.push(BBox {
            class: FutsalClass::Ball,
            x_center: 0.75,
            y_center: 0.80,
            width: 0.025,
            height: 0.025,
        });
        loaded.entries[2].status = ReviewStatus::Reviewed;

        let (_, txt_written) = save_workspace_progress(
            loaded.root_dir.as_deref(),
            &mut loaded.entries,
            Some(2),
            true,
            true,
            true,
        )
        .unwrap();
        assert!(txt_written >= 2);
        // Live YOLO .txt file for frame_003 was also persisted directly on disk!
        assert!(lbls.join("frame_003.txt").is_file());

        let reloaded = load_dataset_from_paths(std::slice::from_ref(&root)).unwrap();
        assert_eq!(reloaded.restored_count, 3);
        assert_eq!(reloaded.saved_dark_mode, Some(true));
        assert_eq!(reloaded.saved_touchpad_pan, Some(true));
        assert_eq!(reloaded.entries[2].status, ReviewStatus::Reviewed);
        assert_eq!(reloaded.entries[2].boxes.len(), 1);
        assert_eq!(reloaded.entries[2].boxes[0].class, FutsalClass::Ball);
        assert_eq!(
            reloaded.last_selected_key.as_deref(),
            Some("frame_003.jpeg")
        );

        let _ = fs::remove_dir_all(&root);
    }
}
