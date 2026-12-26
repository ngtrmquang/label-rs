use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::io::yolo::{format_yolo_labels, generate_roboflow_data_yaml};
use crate::model::{ClassDef, ExportFilter, ImageEntry};

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub output_dir: PathBuf,
    pub filter: ExportFilter,
}

#[derive(Debug, Clone)]
pub struct ExportSummary {
    pub output_dir: PathBuf,
    pub exported_images: usize,
    pub exported_boxes: usize,
    pub empty_background_images: usize,
    pub skipped_corrupt_boxes: usize,
}

/// Exports the dataset with the active dynamic `classes` into a Roboflow-ready folder structure:
/// `images/`, `labels/`, and root `data.yaml`.
pub fn export_for_roboflow(
    entries: &[ImageEntry],
    classes: &[ClassDef],
    options: &ExportOptions,
) -> Result<ExportSummary, String> {
    if classes.is_empty() {
        return Err("Define at least 1 class before exporting.".to_string());
    }

    let selected: Vec<&ImageEntry> = entries
        .iter()
        .filter(|entry| match options.filter {
            ExportFilter::AllImages => true,
            ExportFilter::ReviewedOnly => entry.status.is_reviewed(),
        })
        .collect();

    if selected.is_empty() {
        return Err(match options.filter {
            ExportFilter::AllImages => "No images loaded to export.".to_string(),
            ExportFilter::ReviewedOnly => {
                "No reviewed images found. Mark frames as Reviewed [R] or choose 'All images'."
                    .to_string()
            }
        });
    }

    let images_dir = options.output_dir.join("images");
    let labels_dir = options.output_dir.join("labels");

    fs::create_dir_all(&images_dir)
        .map_err(|e| format!("Failed to create {}: {e}", images_dir.display()))?;
    fs::create_dir_all(&labels_dir)
        .map_err(|e| format!("Failed to create {}: {e}", labels_dir.display()))?;

    let valid_ids: HashSet<u32> = classes.iter().map(|c| c.id).collect();
    let mut used_stems_lower: HashSet<String> = HashSet::with_capacity(selected.len());
    let mut exported_images = 0usize;
    let mut exported_boxes = 0usize;
    let mut empty_background_images = 0usize;
    let mut skipped_corrupt_boxes = 0usize;

    for entry in selected {
        if !entry.image_path.is_file() {
            return Err(format!(
                "Source image missing on disk: {}",
                entry.image_path.display()
            ));
        }

        let (out_image_name, out_stem) = unique_filename_preserving_original(
            &entry.image_path,
            &entry.file_name,
            &mut used_stems_lower,
        );

        let dst_image_path = images_dir.join(&out_image_name);
        let dst_label_path = labels_dir.join(format!("{out_stem}.txt"));

        if !same_file_path(&entry.image_path, &dst_image_path) {
            fs::copy(&entry.image_path, &dst_image_path).map_err(|e| {
                format!(
                    "Failed copying {} -> {}: {e}",
                    entry.image_path.display(),
                    dst_image_path.display()
                )
            })?;
        }

        let (label_content, skipped) = format_yolo_labels(&entry.boxes, Some(&valid_ids));
        skipped_corrupt_boxes += skipped;

        let valid_lines = label_content.lines().count();
        if valid_lines == 0 {
            empty_background_images += 1;
        } else {
            exported_boxes += valid_lines;
        }

        fs::write(&dst_label_path, label_content).map_err(|e| {
            format!(
                "Failed writing label file {}: {e}",
                dst_label_path.display()
            )
        })?;

        exported_images += 1;
    }

    let data_yaml_path = options.output_dir.join("data.yaml");
    fs::write(&data_yaml_path, generate_roboflow_data_yaml(classes))
        .map_err(|e| format!("Failed writing {}: {e}", data_yaml_path.display()))?;

    Ok(ExportSummary {
        output_dir: options.output_dir.clone(),
        exported_images,
        exported_boxes,
        empty_background_images,
        skipped_corrupt_boxes,
    })
}

fn unique_filename_preserving_original(
    image_path: &Path,
    original_file_name: &str,
    used_stems_lower: &mut HashSet<String>,
) -> (String, String) {
    let path_obj = Path::new(original_file_name);
    let stem = path_obj
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("frame");
    let ext = path_obj
        .extension()
        .and_then(|e| e.to_str())
        .or_else(|| image_path.extension().and_then(|e| e.to_str()))
        .unwrap_or("jpg");

    let candidate_lower = stem.to_ascii_lowercase();
    if used_stems_lower.insert(candidate_lower) {
        return (original_file_name.to_string(), stem.to_string());
    }

    let mut suffix = 2usize;
    loop {
        let disambiguated_stem = format!("{stem}_{suffix}");
        if used_stems_lower.insert(disambiguated_stem.to_ascii_lowercase()) {
            let disambiguated_name = format!("{disambiguated_stem}.{ext}");
            return (disambiguated_name, disambiguated_stem);
        }
        suffix += 1;
    }
}

fn same_file_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BBox, ReviewStatus};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn exports_dynamic_classes_roboflow_bundle() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("label_rs_exp_{nonce}"));
        let src_dir = base.join("src");
        let out_dir = base.join("out");
        fs::create_dir_all(&src_dir).unwrap();

        let img1 = src_dir.join("traffic_01.jpg");
        let img2 = src_dir.join("traffic_02.jpg");
        fs::write(&img1, b"jpg1").unwrap();
        fs::write(&img2, b"jpg2").unwrap();

        let classes = vec![
            ClassDef::new(0, "car", [59, 130, 246]),
            ClassDef::new(1, "motorbike", [204, 255, 0]),
        ];

        let mut e1 = ImageEntry::new(
            img1,
            "traffic_01.jpg".into(),
            "traffic_01.jpg".into(),
            None,
            vec![BBox {
                class_id: 1,
                x_center: 0.5,
                y_center: 0.5,
                width: 0.1,
                height: 0.2,
            }],
        );
        e1.status = ReviewStatus::Reviewed;

        let mut e2 = ImageEntry::new(
            img2,
            "traffic_02.jpg".into(),
            "traffic_02.jpg".into(),
            None,
            vec![],
        );
        e2.status = ReviewStatus::Reviewed;

        let sum = export_for_roboflow(
            &[e1, e2],
            &classes,
            &ExportOptions {
                output_dir: out_dir.clone(),
                filter: ExportFilter::ReviewedOnly,
            },
        )
        .unwrap();

        assert_eq!(sum.exported_images, 2);
        assert_eq!(sum.exported_boxes, 1);
        assert_eq!(sum.empty_background_images, 1);

        let yaml = fs::read_to_string(out_dir.join("data.yaml")).unwrap();
        assert!(yaml.contains("nc: 2"));
        assert!(yaml.contains("names: ['car', 'motorbike']"));

        let _ = fs::remove_dir_all(&base);
    }
}
