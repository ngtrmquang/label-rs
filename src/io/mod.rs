pub mod export;
pub mod yolo;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::io::yolo::{
    find_matching_label_path, find_nearby_data_yaml, format_yolo_labels,
    load_classes_from_data_yaml, parse_yolo_label_file,
};
use crate::model::{ClassDef, ImageEntry, SavedImageRecord, WorkspaceProgressFile};
use crate::presets::{futsal_preset, palette_color};

/// Dataset-local workspace progress file (stores boxes, review status, and project class schema).
/// Global app settings (`dark_mode`, `touchpad_pan`, `recent_projects`) live in OS `AppConfig`.
pub const WORKSPACE_SAVE_FILENAME: &str = ".label_rs_workspace.json";

pub struct LoadedDataset {
    pub root_dir: Option<PathBuf>,
    pub entries: Vec<ImageEntry>,
    pub classes: Vec<ClassDef>,
    pub classes_source_note: String,
    pub restored_count: usize,
    pub last_selected_key: Option<String>,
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

/// Scans folders / image files, loads matching YOLO `.txt` labels, resolves project classes from
/// `.label_rs_workspace.json` or `data.yaml` (or `fallback_classes`), and auto-adds placeholder
/// classes for any higher class IDs discovered in `.txt` files so zero boxes are ever lost.
pub fn load_dataset_from_paths(
    paths: &[PathBuf],
    fallback_classes: &[ClassDef],
) -> Result<LoadedDataset, String> {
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
    let saved_ws = load_workspace_progress(root_dir.as_deref());

    let yaml_path = explicit_yaml.or_else(|| root_dir.as_deref().and_then(find_nearby_data_yaml));
    let yaml_classes = yaml_path
        .as_deref()
        .and_then(|yp| load_classes_from_data_yaml(yp).ok());

    let (mut classes, classes_source_note) = if let Some(ws_classes) = saved_ws
        .as_ref()
        .filter(|ws| !ws.classes.is_empty())
        .map(|ws| ws.classes.clone())
    {
        (ws_classes, "workspace".to_string())
    } else if let Some(yc) = yaml_classes {
        let yn = yaml_path
            .as_deref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "data.yaml".to_string());
        (yc, yn)
    } else if !fallback_classes.is_empty() {
        (fallback_classes.to_vec(), "active preset".to_string())
    } else {
        (futsal_preset().classes, "Futsal preset".to_string())
    };

    let mut entries = Vec::with_capacity(image_paths.len());
    let mut restored_count = 0usize;
    let mut skipped_label_lines = 0usize;
    let mut discovered_ids = BTreeSet::new();

    for img_path in image_paths {
        let file_name = img_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "image.jpg".to_string());

        let rel_key = make_relative_key(&img_path, root_dir.as_deref());
        let label_path = find_matching_label_path(&img_path);

        let (boxes, skipped) = match &label_path {
            Some(lp) => parse_yolo_label_file(lp).unwrap_or_else(|_| (Vec::new(), 0)),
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

        for b in &entry.boxes {
            discovered_ids.insert(b.class_id);
        }

        entries.push(entry);
    }

    // Ensure every class_id present in loaded `.txt` labels has a ClassDef entry
    let known_ids: HashSet<u32> = classes.iter().map(|c| c.id).collect();
    for id in discovered_ids {
        if !known_ids.contains(&id) {
            classes.push(ClassDef::new(
                id,
                format!("class_{id}"),
                palette_color(id as usize),
            ));
        }
    }
    classes.sort_by_key(|c| c.id);

    let last_selected_key = saved_ws.and_then(|ws| ws.last_selected_key);

    Ok(LoadedDataset {
        root_dir,
        entries,
        classes,
        classes_source_note,
        restored_count,
        last_selected_key,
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

pub fn sync_single_entry_yolo_label(
    entry: &mut ImageEntry,
    root_dir: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    if entry.boxes.is_empty() && !entry.status.is_reviewed() && entry.source_label_path.is_none() {
        return Ok(None);
    }

    let target_path = resolve_target_label_path(entry, root_dir);
    if let Some(parent) = target_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
    }

    let (formatted, _) = format_yolo_labels(&entry.boxes, None);
    fs::write(&target_path, formatted)
        .map_err(|e| format!("Failed writing {}: {e}", target_path.display()))?;
    entry.source_label_path = Some(target_path.clone());
    Ok(Some(target_path))
}

/// Atomically persists dataset-specific workspace state (`.label_rs_workspace.json`)
/// AND writes live YOLO `.txt` label backups on disk.
pub fn save_workspace_progress(
    root_dir: Option<&Path>,
    entries: &mut [ImageEntry],
    classes: &[ClassDef],
    selected_idx: Option<usize>,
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
        version: 1,
        dataset_root: root_dir
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        last_selected_key,
        classes: classes.to_vec(),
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
    use crate::model::{BBox, ReviewStatus};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn auto_loads_classes_from_data_yaml_and_discovers_extra_ids() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("label_rs_io_{nonce}"));
        let imgs = root.join("images");
        let lbls = root.join("labels");
        fs::create_dir_all(&imgs).unwrap();
        fs::create_dir_all(&lbls).unwrap();

        let custom_classes = vec![
            ClassDef::new(0, "helmet", [255, 200, 0]),
            ClassDef::new(1, "vest", [0, 200, 100]),
        ];
        fs::write(
            root.join("data.yaml"),
            generate_roboflow_data_yaml(&custom_classes),
        )
        .unwrap();
        fs::write(imgs.join("site_01.jpg"), b"jpg").unwrap();
        // Label file contains ID 0 and an undocumented ID 5 -> must keep ID 5 as `class_5`
        fs::write(
            lbls.join("site_01.txt"),
            "0 0.5 0.5 0.2 0.2\n5 0.3 0.3 0.1 0.1\n",
        )
        .unwrap();

        let mut loaded = load_dataset_from_paths(std::slice::from_ref(&root), &[]).unwrap();
        assert_eq!(loaded.classes.len(), 3);
        assert_eq!(loaded.classes[0].name, "helmet");
        assert_eq!(loaded.classes[1].name, "vest");
        assert_eq!(loaded.classes[2].id, 5);
        assert_eq!(loaded.classes[2].name, "class_5");

        loaded.entries[0].boxes.push(BBox {
            class_id: 1,
            x_center: 0.7,
            y_center: 0.7,
            width: 0.15,
            height: 0.25,
        });
        loaded.entries[0].status = ReviewStatus::Reviewed;
        loaded.classes[2].name = "cone".to_string();

        save_workspace_progress(
            loaded.root_dir.as_deref(),
            &mut loaded.entries,
            &loaded.classes,
            Some(0),
            true,
        )
        .unwrap();

        let reloaded = load_dataset_from_paths(std::slice::from_ref(&root), &[]).unwrap();
        assert_eq!(reloaded.classes[2].name, "cone");
        assert_eq!(reloaded.entries[0].boxes.len(), 3);
        assert_eq!(reloaded.entries[0].status, ReviewStatus::Reviewed);

        let _ = fs::remove_dir_all(&root);
    }
}
