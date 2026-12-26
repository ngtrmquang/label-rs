use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::model::{BBox, ClassDef, MIN_NORM_SPAN};
use crate::presets::palette_color;

/// Locates a matching `<stem>.txt` YOLO annotation file for `image_path` across standard layouts:
/// 1. Same directory (`dir/frame_01.jpg` -> `dir/frame_01.txt`)
/// 2. Sibling `labels/` directory (`.../images/sub/frame_01.jpg` or `.../frames/...` -> `.../labels/sub/frame_01.txt`)
/// 3. Nested `labels/` subdirectory (`dir/frame_01.jpg` -> `dir/labels/frame_01.txt`)
pub fn find_matching_label_path(image_path: &Path) -> Option<PathBuf> {
    let stem = image_path.file_stem()?.to_str()?;
    // Never treat YOLO `classes.txt` as an image annotation if an image happens to be named `classes.jpg`
    if stem.eq_ignore_ascii_case("classes") {
        return None;
    }
    let label_filename = format!("{stem}.txt");

    let same_dir = image_path.with_file_name(&label_filename);
    if same_dir.is_file() {
        return Some(same_dir);
    }

    let components: Vec<_> = image_path.components().collect();
    for idx in (0..components.len().saturating_sub(1)).rev() {
        let comp_str = components[idx].as_os_str().to_string_lossy();
        if comp_str.eq_ignore_ascii_case("images") || comp_str.eq_ignore_ascii_case("frames") {
            let mut candidate = PathBuf::new();
            for c in &components[..idx] {
                candidate.push(c.as_os_str());
            }
            candidate.push("labels");
            for c in &components[idx + 1..components.len() - 1] {
                candidate.push(c.as_os_str());
            }
            candidate.push(&label_filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    if let Some(parent) = image_path.parent() {
        let nested = parent.join("labels").join(&label_filename);
        if nested.is_file() {
            return Some(nested);
        }
    }

    None
}

/// Parses a normalized YOLO `.txt` label file with arbitrary dynamic `u32` class IDs.
pub fn parse_yolo_label_file(label_path: &Path) -> Result<(Vec<BBox>, usize), String> {
    if !label_path.exists() {
        return Ok((Vec::new(), 0));
    }

    let content = fs::read_to_string(label_path)
        .map_err(|e| format!("Failed to read {}: {e}", label_path.display()))?;

    Ok(parse_yolo_label_str(&content))
}

pub fn parse_yolo_label_str(content: &str) -> (Vec<BBox>, usize) {
    let mut boxes = Vec::new();
    let mut skipped = 0usize;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 5 && parts.len() != 6 {
            skipped += 1;
            continue;
        }

        let Ok(class_id) = parts[0].parse::<u32>() else {
            skipped += 1;
            continue;
        };

        let (Ok(xc), Ok(yc), Ok(w), Ok(h)) = (
            parts[1].parse::<f32>(),
            parts[2].parse::<f32>(),
            parts[3].parse::<f32>(),
            parts[4].parse::<f32>(),
        ) else {
            skipped += 1;
            continue;
        };

        let candidate = BBox {
            class_id,
            x_center: xc,
            y_center: yc,
            width: w,
            height: h,
        };

        if let Some(clean) = candidate.sanitized() {
            boxes.push(clean);
        } else {
            skipped += 1;
        }
    }

    (boxes, skipped)
}

/// Formats bounding boxes strictly into Roboflow-compatible normalized YOLO format:
/// `<class_id> <x_center> <y_center> <width> <height>` (clamped to `[0.0, 1.0]`, 6 decimal places).
/// When `valid_ids` is `Some`, filters out boxes referencing deleted class IDs.
pub fn format_yolo_labels(boxes: &[BBox], valid_ids: Option<&HashSet<u32>>) -> (String, usize) {
    let mut out = String::new();
    let mut skipped = 0usize;

    for bbox in boxes {
        if let Some(allowed) = valid_ids {
            if !allowed.contains(&bbox.class_id) {
                skipped += 1;
                continue;
            }
        }

        let Some(clean) = bbox.sanitized() else {
            skipped += 1;
            continue;
        };

        let xc = clean.x_center.clamp(0.0, 1.0);
        let yc = clean.y_center.clamp(0.0, 1.0);
        let w = clean.width.clamp(0.0, 1.0);
        let h = clean.height.clamp(0.0, 1.0);

        if w < MIN_NORM_SPAN || h < MIN_NORM_SPAN {
            skipped += 1;
            continue;
        }

        let w_fmt = format!("{w:.6}");
        let h_fmt = format!("{h:.6}");
        if w_fmt == "0.000000" || h_fmt == "0.000000" {
            skipped += 1;
            continue;
        }

        let line = format!("{} {:.6} {:.6} {} {}\n", clean.class_id, xc, yc, w_fmt, h_fmt);
        out.push_str(&line);
    }

    (out, skipped)
}

/// Generates a Roboflow & Ultralytics YOLOv8/YOLOv11 compatible `data.yaml` from dynamic `classes`.
pub fn generate_roboflow_data_yaml(classes: &[ClassDef]) -> String {
    if classes.is_empty() {
        return "train: ./images\nval: ./images\n\nnc: 1\nnames: ['object']\n".to_string();
    }

    let max_id = classes.iter().map(|c| c.id).max().unwrap_or(0);
    let mut by_id: BTreeMap<u32, &str> = BTreeMap::new();
    for c in classes {
        by_id.insert(c.id, c.name.as_str());
    }

    let nc = (max_id + 1) as usize;
    let mut quoted_names = Vec::with_capacity(nc);
    for id in 0..=max_id {
        let raw_name = by_id
            .get(&id)
            .copied()
            .map(str::to_string)
            .unwrap_or_else(|| format!("unused_{id}"));
        let escaped = raw_name.replace('\'', "''");
        quoted_names.push(format!("'{escaped}'"));
    }

    format!(
        "train: ./images\nval: ./images\n\nnc: {}\nnames: [{}]\n",
        nc,
        quoted_names.join(", ")
    )
}

/// Searches `dir` and up to two parent directories for an existing `data.yaml` (or `classes.txt`).
pub fn find_nearby_data_yaml(dir: &Path) -> Option<PathBuf> {
    let mut cursor = Some(dir);
    for _ in 0..3 {
        let current = cursor?;
        for candidate_name in ["data.yaml", "data.yml", "dataset.yaml"] {
            let candidate = current.join(candidate_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        cursor = current.parent();
    }
    None
}

/// Parses class definitions directly from an existing YOLO `data.yaml` file.
pub fn load_classes_from_data_yaml(path: &Path) -> Result<Vec<ClassDef>, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let classes = parse_classes_from_data_yaml_str(&content);
    if classes.is_empty() {
        return Err(format!(
            "No valid `names` list or mapping found in {}.",
            path.display()
        ));
    }
    Ok(classes)
}

pub fn parse_classes_from_data_yaml_str(content: &str) -> Vec<ClassDef> {
    let mut list_names: Vec<String> = Vec::new();
    let mut keyed_names: BTreeMap<u32, String> = BTreeMap::new();

    let mut in_names_block = false;
    let mut collecting_flow_brackets = false;
    let mut flow_buffer = String::new();

    for raw_line in content.lines() {
        let line_no_comment = strip_yaml_comment(raw_line);
        let trimmed = line_no_comment.trim();
        if trimmed.is_empty() {
            continue;
        }

        if collecting_flow_brackets {
            flow_buffer.push(' ');
            flow_buffer.push_str(trimmed);
            if let Some(end_idx) = flow_buffer.find(']') {
                let inside = &flow_buffer[..end_idx];
                list_names = parse_flow_array_items(inside);
                collecting_flow_brackets = false;
                in_names_block = false;
            }
            continue;
        }

        let is_indented = line_no_comment.starts_with(' ') || line_no_comment.starts_with('\t');

        if in_names_block && is_indented {
            if let Some(rest) = trimmed.strip_prefix('-') {
                let item = unquote_yaml_scalar(rest.trim());
                if !item.is_empty() {
                    list_names.push(item);
                }
                continue;
            } else if let Some((k, v)) = trimmed.split_once(':') {
                if let Ok(idx) = k.trim().parse::<u32>() {
                    let name = unquote_yaml_scalar(v.trim());
                    if !name.is_empty() {
                        keyed_names.insert(idx, name);
                    }
                    continue;
                }
            }
        }

        if !is_indented {
            in_names_block = false;
        }

        if let Some((key, val)) = trimmed.split_once(':') {
            let key = key.trim();
            let val = val.trim();
            if key == "names" {
                if val.is_empty() {
                    in_names_block = true;
                } else if let Some(after_open) = val.strip_prefix('[') {
                    if let Some(end_idx) = after_open.find(']') {
                        list_names = parse_flow_array_items(&after_open[..end_idx]);
                    } else {
                        collecting_flow_brackets = true;
                        flow_buffer.clear();
                        flow_buffer.push_str(after_open);
                    }
                }
            }
        }
    }

    if !list_names.is_empty() {
        list_names
            .into_iter()
            .enumerate()
            .map(|(i, name)| ClassDef::new(i as u32, name, palette_color(i)))
            .collect()
    } else {
        keyed_names
            .into_iter()
            .map(|(id, name)| ClassDef::new(id, name, palette_color(id as usize)))
            .collect()
    }
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_flow_array_items(inside: &str) -> Vec<String> {
    inside
        .split(',')
        .map(|part| unquote_yaml_scalar(part.trim()))
        .filter(|s| !s.is_empty())
        .collect()
}

fn unquote_yaml_scalar(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('\'') && s.ends_with('\''))
            || (s.starts_with('"') && s.ends_with('"')))
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_data_yaml_roundtrips_arbitrary_classes() {
        let classes = vec![
            ClassDef::new(0, "car", [59, 130, 246]),
            ClassDef::new(1, "motorbike", [204, 255, 0]),
            ClassDef::new(2, "pedestrian", [230, 0, 92]),
        ];
        let yaml = generate_roboflow_data_yaml(&classes);
        assert!(yaml.contains("nc: 3"));
        assert!(yaml.contains("names: ['car', 'motorbike', 'pedestrian']"));

        let parsed = parse_classes_from_data_yaml_str(&yaml);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].name, "car");
        assert_eq!(parsed[1].name, "motorbike");
        assert_eq!(parsed[2].name, "pedestrian");
    }

    #[test]
    fn parses_high_class_ids_for_coco80() {
        let raw = "32 0.500000 0.250000 0.040000 0.060000\n79 0.300000 0.400000 0.100000 0.200000\n";
        let (boxes, skipped) = parse_yolo_label_str(raw);
        assert_eq!(skipped, 0);
        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[0].class_id, 32);
        assert_eq!(boxes[1].class_id, 79);
    }
}
