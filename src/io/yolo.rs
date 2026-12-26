use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::model::{
    BBox, DataYamlVerification, DataYamlVerificationKind, FutsalClass, MIN_NORM_SPAN,
};

/// Locates a matching `<stem>.txt` YOLO annotation file for `image_path` across standard layouts:
/// 1. Same directory (`dir/frame_01.jpg` -> `dir/frame_01.txt`)
/// 2. Sibling `labels/` directory (`.../images/sub/frame_01.jpg` or `.../frames/...` -> `.../labels/sub/frame_01.txt`)
/// 3. Nested `labels/` subdirectory (`dir/frame_01.jpg` -> `dir/labels/frame_01.txt`)
pub fn find_matching_label_path(image_path: &Path) -> Option<PathBuf> {
    let stem = image_path.file_stem()?.to_str()?;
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

/// Parses a normalized YOLO `.txt` label file.
/// Missing or empty files return `Ok((vec![], 0))`.
/// Unknown/dropped class IDs (such as legacy `referee`) and invalid lines are skipped safely.
pub fn parse_yolo_label_file(
    label_path: &Path,
    remap_table: Option<&[Option<FutsalClass>]>,
) -> Result<(Vec<BBox>, usize), String> {
    if !label_path.exists() {
        return Ok((Vec::new(), 0));
    }

    let content = fs::read_to_string(label_path)
        .map_err(|e| format!("Failed to read {}: {e}", label_path.display()))?;

    Ok(parse_yolo_label_str(&content, remap_table))
}

/// Parses normalized YOLO `.txt` content from a string slice.
pub fn parse_yolo_label_str(
    content: &str,
    remap_table: Option<&[Option<FutsalClass>]>,
) -> (Vec<BBox>, usize) {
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

        let Ok(raw_id) = parts[0].parse::<usize>() else {
            skipped += 1;
            continue;
        };

        let class_opt = if let Some(remap) = remap_table {
            remap.get(raw_id).copied().flatten()
        } else {
            u8::try_from(raw_id).ok().and_then(FutsalClass::from_id)
        };

        let Some(class) = class_opt else {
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
            class,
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
pub fn format_yolo_labels(boxes: &[BBox]) -> (String, usize) {
    let mut out = String::new();
    let mut skipped = 0usize;

    for bbox in boxes {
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

        let line = format!("{} {:.6} {:.6} {} {}\n", clean.class.id(), xc, yc, w_fmt, h_fmt);
        out.push_str(&line);
    }

    (out, skipped)
}

/// Generates the root `data.yaml` file required for Roboflow YOLOv8 / YOLOv11 upload (3 futsal classes).
pub fn generate_roboflow_data_yaml() -> String {
    concat!(
        "train: ./images\n",
        "val: ./images\n",
        "\n",
        "nc: 3\n",
        "names: ['ball', 'goalkeeper', 'player']\n"
    )
    .to_string()
}

/// Searches `dir` and up to two parent directories for an existing `data.yaml`.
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

/// Loads and verifies an existing `data.yaml` against the 3-class Futsal schema:
/// `0: ball`, `1: goalkeeper`, `2: player`.
pub fn load_and_verify_data_yaml(path: &Path) -> Result<DataYamlVerification, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    Ok(verify_data_yaml_str(path.to_path_buf(), &content))
}

pub fn verify_data_yaml_str(path: PathBuf, content: &str) -> DataYamlVerification {
    let (nc, names) = parse_data_yaml_fields(content);

    if names.is_empty() {
        return DataYamlVerification {
            path,
            nc,
            names,
            kind: DataYamlVerificationKind::Mismatch {
                reason: "Could not find `names` list or mapping in data.yaml.".to_string(),
            },
        };
    }

    let exact_names = names.len() == FutsalClass::CANONICAL_NAMES.len()
        && names
            .iter()
            .zip(FutsalClass::CANONICAL_NAMES.iter())
            .all(|(loaded, expected)| loaded.trim().eq_ignore_ascii_case(expected));

    let nc_matches = nc.map(|n| n == 3).unwrap_or(true);

    if exact_names && nc_matches {
        return DataYamlVerification {
            path,
            nc,
            names,
            kind: DataYamlVerificationKind::ExactMatch,
        };
    }

    // Support remapping datasets that have different ordering or an extra `referee` class to drop
    let remap_table: Vec<Option<FutsalClass>> =
        names.iter().map(|n| FutsalClass::from_name(n)).collect();

    if remap_table.iter().any(|m| m.is_some()) {
        let dropped_names: Vec<String> = names
            .iter()
            .zip(remap_table.iter())
            .filter_map(|(name, mapped)| if mapped.is_none() { Some(name.clone()) } else { None })
            .collect();

        return DataYamlVerification {
            path,
            nc,
            names,
            kind: DataYamlVerificationKind::Remappable {
                remap_table,
                dropped_names,
            },
        };
    }

    let reason = format!(
        "Expected nc=3, names=['ball', 'goalkeeper', 'player'], found nc={:?}, names={:?}",
        nc, names
    );

    DataYamlVerification {
        path,
        nc,
        names,
        kind: DataYamlVerificationKind::Mismatch { reason },
    }
}

fn parse_data_yaml_fields(content: &str) -> (Option<usize>, Vec<String>) {
    let mut nc: Option<usize> = None;
    let mut list_names: Vec<String> = Vec::new();
    let mut keyed_names: BTreeMap<usize, String> = BTreeMap::new();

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
                if let Ok(idx) = k.trim().parse::<usize>() {
                    keyed_names.insert(idx, unquote_yaml_scalar(v.trim()));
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
            if key == "nc" {
                nc = val.parse::<usize>().ok();
            } else if key == "names" {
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

    if list_names.is_empty() && !keyed_names.is_empty() {
        if let Some(&max_key) = keyed_names.keys().next_back() {
            for idx in 0..=max_key {
                list_names.push(keyed_names.remove(&idx).unwrap_or_default());
            }
        }
    }

    (nc, list_names)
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
    fn parses_three_futsal_classes_and_skips_legacy_referee() {
        let raw = "\
0 0.500000 0.250000 0.040000 0.060000
1 0.980000 0.500000 0.200000 0.400000
2 0.300000 0.400000 0.100000 0.200000 0.92
3 0.500000 0.500000 0.100000 0.100000
2 0.500000 0.500000 0.000000 0.100000
";
        let (boxes, skipped) = parse_yolo_label_str(raw, None);
        assert_eq!(boxes.len(), 3);
        assert_eq!(skipped, 2); // legacy class 3 (referee) + zero-width box

        assert_eq!(boxes[0].class, FutsalClass::Ball);
        assert_eq!(boxes[1].class, FutsalClass::Goalkeeper);
        assert!((boxes[1].x_center - 0.94).abs() < 1e-5);
        assert!((boxes[1].width - 0.12).abs() < 1e-5);
        assert_eq!(boxes[2].class, FutsalClass::Player);
    }

    #[test]
    fn formats_strict_six_decimals_and_empty_backgrounds() {
        let (empty_txt, skipped_empty) = format_yolo_labels(&[]);
        assert!(empty_txt.is_empty());
        assert_eq!(skipped_empty, 0);

        let b = BBox::from_corners_norm(FutsalClass::Player, 0.1, 0.2, 0.14, 0.26).unwrap();
        let (txt, skipped) = format_yolo_labels(&[b]);
        assert_eq!(skipped, 0);
        assert_eq!(txt, "2 0.120000 0.230000 0.040000 0.060000\n");
    }

    #[test]
    fn verifies_exact_futsal_yaml_and_remaps_four_class_yaml() {
        let exact = generate_roboflow_data_yaml();
        let rep = verify_data_yaml_str(PathBuf::from("data.yaml"), &exact);
        assert!(matches!(rep.kind, DataYamlVerificationKind::ExactMatch));

        // 4-class football YAML with `referee` -> remaps ball/goalkeeper/player and drops referee
        let legacy = "nc: 4\nnames: ['ball', 'player', 'goalkeeper', 'referee']\n";
        let rep2 = verify_data_yaml_str(PathBuf::from("data.yaml"), legacy);
        match rep2.kind {
            DataYamlVerificationKind::Remappable {
                remap_table,
                dropped_names,
            } => {
                assert_eq!(remap_table[0], Some(FutsalClass::Ball));
                assert_eq!(remap_table[1], Some(FutsalClass::Player));
                assert_eq!(remap_table[2], Some(FutsalClass::Goalkeeper));
                assert_eq!(remap_table[3], None);
                assert_eq!(dropped_names, vec!["referee".to_string()]);
            }
            other => panic!("Expected Remappable, got {other:?}"),
        }
    }
}
