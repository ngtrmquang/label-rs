use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::io::yolo::{format_yolo_labels, generate_roboflow_data_yaml};
use crate::model::{ExportFilter, ImageEntry};

/// Options controlling a Roboflow YOLOv8 / YOLOv11 export run.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub output_dir: PathBuf,
    pub filter: ExportFilter,
}

/// Summary statistics returned after completing a Roboflow export.
#[derive(Debug, Clone)]
pub struct ExportSummary {
    pub output_dir: PathBuf,
    pub exported_images: usize,
    pub exported_boxes: usize,
    pub empty_background_images: usize,
    pub skipped_corrupt_boxes: usize,
}

/// Exports the Futsal dataset into a clean Roboflow-ready folder hierarchy:
/// ```text
/// <output_dir>/
/// ├── data.yaml     (nc: 3, names: ['ball', 'goalkeeper', 'player'])
/// ├── images/
/// │   └── <original_filename>.jpg
/// └── labels/
///     └── <original_stem>.txt
/// ```
pub fn export_for_roboflow(
    entries: &[ImageEntry],
    options: &ExportOptions,
) -> Result<ExportSummary, String> {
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

        let (label_content, skipped) = format_yolo_labels(&entry.boxes);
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
    fs::write(&data_yaml_path, generate_roboflow_data_yaml())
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
    use crate::model::{BBox, FutsalClass, ReviewStatus};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn exports_futsal_roboflow_structure_and_empty_background_txt() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("futsal_test_{nonce}"));
        let src_dir = base.join("src_imgs");
        let out_dir = base.join("roboflow_out");
        fs::create_dir_all(&src_dir).unwrap();

        let img1 = src_dir.join("futsal_0001.jpg");
        let img2 = src_dir.join("futsal_0002.jpg");
        let img3 = src_dir.join("futsal_0003.jpg");
        fs::write(&img1, b"fake_jpeg_1").unwrap();
        fs::write(&img2, b"fake_jpeg_2").unwrap();
        fs::write(&img3, b"fake_jpeg_3").unwrap();

        let mut e1 = ImageEntry::new(
            img1,
            "futsal_0001.jpg".into(),
            "futsal_0001.jpg".into(),
            None,
            vec![
                BBox {
                    class: FutsalClass::Ball,
                    x_center: 0.5,
                    y_center: 0.5,
                    width: 0.02,
                    height: 0.03,
                },
                BBox {
                    class: FutsalClass::Player,
                    x_center: 0.2,
                    y_center: 0.2,
                    width: 0.0,
                    height: 0.1,
                },
            ],
        );
        e1.status = ReviewStatus::Reviewed;

        let mut e2 = ImageEntry::new(
            img2,
            "futsal_0002.jpg".into(),
            "futsal_0002.jpg".into(),
            None,
            vec![],
        );
        e2.status = ReviewStatus::Reviewed;

        let e3 = ImageEntry::new(
            img3,
            "futsal_0003.jpg".into(),
            "futsal_0003.jpg".into(),
            None,
            vec![],
        );

        let summary = export_for_roboflow(
            &[e1, e2, e3],
            &ExportOptions {
                output_dir: out_dir.clone(),
                filter: ExportFilter::ReviewedOnly,
            },
        )
        .unwrap();

        assert_eq!(summary.exported_images, 2);
        assert_eq!(summary.exported_boxes, 1);
        assert_eq!(summary.empty_background_images, 1);
        assert_eq!(summary.skipped_corrupt_boxes, 1);

        let lbl1 = fs::read_to_string(out_dir.join("labels/futsal_0001.txt")).unwrap();
        assert_eq!(lbl1, "0 0.500000 0.500000 0.020000 0.030000\n");

        let lbl2 = fs::read_to_string(out_dir.join("labels/futsal_0002.txt")).unwrap();
        assert_eq!(lbl2, "");

        let yaml = fs::read_to_string(out_dir.join("data.yaml")).unwrap();
        assert!(yaml.contains("names: ['ball', 'goalkeeper', 'player']"));
        assert!(yaml.contains("nc: 3"));

        let _ = fs::remove_dir_all(&base);
    }
}
