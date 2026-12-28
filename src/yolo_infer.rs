use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;

use egui::Context;
use image::imageops::FilterType;
use tract_onnx::prelude::*;
use tract_onnx::tract_hir::infer::Factoid;

use crate::config::YoloSettings;
use crate::model::{BBox, ClassDef};

const COCO_80_NAMES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

type RunnablePlan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

struct LoadedYoloModel {
    path: PathBuf,
    net_w: u32,
    net_h: u32,
    plan: RunnablePlan,
}

#[derive(Debug, Clone)]
pub struct FrameJobItem {
    pub entry_idx: usize,
    pub image_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct AutoLabelJob {
    pub model_path: PathBuf,
    pub settings: YoloSettings,
    pub project_classes: Vec<ClassDef>,
    pub frames: Vec<FrameJobItem>,
}

#[derive(Debug)]
pub enum AutoLabelEvent {
    Status(String),
    FrameDetected {
        entry_idx: usize,
        image_path: PathBuf,
        boxes: Vec<BBox>,
        done_count: usize,
        total_count: usize,
    },
    Finished {
        processed_frames: usize,
        total_boxes_added: usize,
        cancelled: bool,
    },
    Error(String),
}

pub struct AutoLabelWorker {
    job_tx: Sender<AutoLabelJob>,
    pub event_rx: Receiver<AutoLabelEvent>,
    cancel_flag: Arc<AtomicBool>,
    busy_flag: Arc<AtomicBool>,
}

impl AutoLabelWorker {
    pub fn new(egui_ctx: Context) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<AutoLabelJob>();
        let (event_tx, event_rx) = mpsc::channel::<AutoLabelEvent>();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let busy_flag = Arc::new(AtomicBool::new(false));

        let cancel_clone = Arc::clone(&cancel_flag);
        let busy_clone = Arc::clone(&busy_flag);

        let _ = thread::Builder::new()
            .name("label-rs-yolo-worker".to_string())
            .spawn(move || {
                let mut cached_model: Option<LoadedYoloModel> = None;

                while let Ok(job) = job_rx.recv() {
                    busy_clone.store(true, Ordering::SeqCst);
                    cancel_clone.store(false, Ordering::SeqCst);

                    Self::execute_job(
                        &mut cached_model,
                        job,
                        &event_tx,
                        &cancel_clone,
                        &egui_ctx,
                    );

                    busy_clone.store(false, Ordering::SeqCst);
                    egui_ctx.request_repaint();
                }
            });

        Self {
            job_tx,
            event_rx,
            cancel_flag,
            busy_flag,
        }
    }

    #[inline]
    pub fn is_busy(&self) -> bool {
        self.busy_flag.load(Ordering::SeqCst)
    }

    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn start_job(&self, job: AutoLabelJob) -> Result<(), String> {
        if self.is_busy() {
            return Err("Auto-Label is already running. Wait or click Cancel first.".to_string());
        }
        self.job_tx
            .send(job)
            .map_err(|e| format!("Failed starting YOLO worker: {e}"))
    }

    fn execute_job(
        cached_model: &mut Option<LoadedYoloModel>,
        job: AutoLabelJob,
        event_tx: &Sender<AutoLabelEvent>,
        cancel_flag: &AtomicBool,
        egui_ctx: &Context,
    ) {
        let needs_reload = cached_model
            .as_ref()
            .map(|m| m.path != job.model_path)
            .unwrap_or(true);

        if needs_reload {
            let fname = job
                .model_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy();
            let _ = event_tx.send(AutoLabelEvent::Status(format!(
                "Loading & optimizing {fname}..."
            )));
            egui_ctx.request_repaint();

            match load_yolo_onnx_model(&job.model_path) {
                Ok(loaded) => *cached_model = Some(loaded),
                Err(err) => {
                    let _ = event_tx.send(AutoLabelEvent::Error(err));
                    return;
                }
            }
        }

        let model = cached_model.as_ref().unwrap();
        let total = job.frames.len();
        let mut processed = 0usize;
        let mut total_boxes = 0usize;

        for (idx, item) in job.frames.iter().enumerate() {
            if cancel_flag.load(Ordering::SeqCst) {
                let _ = event_tx.send(AutoLabelEvent::Finished {
                    processed_frames: processed,
                    total_boxes_added: total_boxes,
                    cancelled: true,
                });
                return;
            }

            match infer_single_image(
                model,
                &item.image_path,
                &job.settings,
                &job.project_classes,
            ) {
                Ok(boxes) => {
                    processed += 1;
                    total_boxes += boxes.len();
                    let _ = event_tx.send(AutoLabelEvent::FrameDetected {
                        entry_idx: item.entry_idx,
                        image_path: item.image_path.clone(),
                        boxes,
                        done_count: idx + 1,
                        total_count: total,
                    });
                    egui_ctx.request_repaint();
                }
                Err(err) => {
                    let _ = event_tx.send(AutoLabelEvent::Error(err));
                    return;
                }
            }
        }

        let _ = event_tx.send(AutoLabelEvent::Finished {
            processed_frames: processed,
            total_boxes_added: total_boxes,
            cancelled: false,
        });
    }
}

fn load_yolo_onnx_model(path: &Path) -> Result<LoadedYoloModel, String> {
    if !path.is_file() {
        return Err(format!("ONNX model file not found: {}", path.display()));
    }

    let mut model = tract_onnx::onnx()
        .model_for_path(path)
        .map_err(|e| format!("Failed reading ONNX file {}: {e}", path.display()))?;

    let (net_h, net_w) = detect_or_default_input_hw(&model, 640);

    model
        .set_input_fact(
            0,
            f32::fact([1, 3, net_h as usize, net_w as usize]).into(),
        )
        .map_err(|e| format!("Failed setting ONNX input shape [1,3,{net_h},{net_w}]: {e}"))?;

    let plan = model
        .into_optimized()
        .map_err(|e| format!("ONNX graph optimization failed: {e}"))?
        .into_runnable()
        .map_err(|e| format!("ONNX runnable plan creation failed: {e}"))?;

    Ok(LoadedYoloModel {
        path: path.to_path_buf(),
        net_w,
        net_h,
        plan,
    })
}

fn detect_or_default_input_hw(model: &InferenceModel, default_size: u32) -> (u32, u32) {
    if let Ok(fact) = model.input_fact(0) {
        if fact.shape.rank().concretize() == Some(4) {
            let h_opt = fact
                .shape
                .dim(2)
                .and_then(|d| d.concretize())
                .and_then(|td| td.to_i64().ok());
            let w_opt = fact
                .shape
                .dim(3)
                .and_then(|d| d.concretize())
                .and_then(|td| td.to_i64().ok());
            if let (Some(h), Some(w)) = (h_opt, w_opt) {
                if (64..=2560).contains(&h) && (64..=2560).contains(&w) {
                    return (h as u32, w as u32);
                }
            }
        }
    }
    (default_size, default_size)
}

#[derive(Debug, Clone, Copy)]
struct RawDetection {
    target_class_id: u32,
    score: f32,

    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

fn infer_single_image(
    model: &LoadedYoloModel,
    image_path: &Path,
    settings: &YoloSettings,
    project_classes: &[ClassDef],
) -> Result<Vec<BBox>, String> {
    let dyn_img = image::open(image_path)
        .map_err(|e| format!("Failed opening {}: {e}", image_path.display()))?;
    let rgb = dyn_img.to_rgb8();
    let (orig_w, orig_h) = rgb.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Ok(Vec::new());
    }

    let net_w = model.net_w;
    let net_h = model.net_h;
    let scale = (net_w as f32 / orig_w as f32).min(net_h as f32 / orig_h as f32);
    let resized_w = ((orig_w as f32 * scale).round() as u32).clamp(1, net_w);
    let resized_h = ((orig_h as f32 * scale).round() as u32).clamp(1, net_h);
    let pad_x = (net_w - resized_w) / 2;
    let pad_y = (net_h - resized_h) / 2;

    let resized = image::imageops::resize(&rgb, resized_w, resized_h, FilterType::Triangle);

    let plane_len = (net_w as usize) * (net_h as usize);
    let mut nchw = vec![114.0_f32 / 255.0; 3 * plane_len];
    let inv255 = 1.0_f32 / 255.0;

    for y in 0..resized_h {
        let dst_row = ((y + pad_y) as usize) * (net_w as usize);
        for x in 0..resized_w {
            let px = resized.get_pixel(x, y);
            let dst_idx = dst_row + ((x + pad_x) as usize);
            nchw[dst_idx] = (px[0] as f32) * inv255;
            nchw[plane_len + dst_idx] = (px[1] as f32) * inv255;
            nchw[2 * plane_len + dst_idx] = (px[2] as f32) * inv255;
        }
    }

    let input_tensor: Tensor = tract_ndarray::Array4::from_shape_vec(
        (1, 3, net_h as usize, net_w as usize),
        nchw,
    )
    .map_err(|e| format!("Failed creating NCHW tensor: {e}"))?
    .into();

    let outputs = model
        .plan
        .run(tvec!(input_tensor.into()))
        .map_err(|e| format!("YOLO ONNX inference failed: {e}"))?;

    let out_view = outputs[0]
        .to_array_view::<f32>()
        .map_err(|e| format!("Unexpected YOLO output tensor type (expected f32): {e}"))?;

    let candidates = decode_yolo_output(&out_view, settings, project_classes)?;
    let kept = apply_per_class_nms(candidates, settings.iou_threshold.clamp(0.1, 0.95));

    let eff_w = (orig_w as f32) * scale;
    let eff_h = (orig_h as f32) * scale;
    let mut boxes = Vec::with_capacity(kept.len());

    for det in kept {
        let nx1 = (det.x1 - pad_x as f32) / eff_w;
        let ny1 = (det.y1 - pad_y as f32) / eff_h;
        let nx2 = (det.x2 - pad_x as f32) / eff_w;
        let ny2 = (det.y2 - pad_y as f32) / eff_h;

        if let Some(bbox) = BBox::from_corners_norm(det.target_class_id, nx1, ny1, nx2, ny2) {
            boxes.push(bbox);
        }
    }

    Ok(boxes)
}

fn decode_yolo_output(
    out: &tract_ndarray::ArrayViewD<'_, f32>,
    settings: &YoloSettings,
    project_classes: &[ClassDef],
) -> Result<Vec<RawDetection>, String> {
    let shape = out.shape();
    let (d1, d2, has_batch) = match shape.len() {
        3 if shape[0] == 1 => (shape[1], shape[2], true),
        2 => (shape[0], shape[1], false),
        _ => {
            return Err(format!(
                "Unsupported YOLO output tensor shape {:?} (expected [1, 4+nc, N] or [1, N, 6]).",
                shape
            ));
        }
    };

    let get_val = |r: usize, c: usize| -> f32 {
        if has_batch {
            out[[0, r, c]]
        } else {
            out[[r, c]]
        }
    };

    if d2 == 6 && d1 <= 1000 {

        let map_table = build_class_mapping(80, settings, project_classes);
        let custom_table = build_class_mapping(project_classes.len(), settings, project_classes);
        let mut out_dets = Vec::new();
        for i in 0..d1 {
            let score = get_val(i, 4);
            if score < 0.05 {
                continue;
            }
            let raw_cls = get_val(i, 5).round().max(0.0) as usize;
            let mapped = map_table
                .get(raw_cls)
                .and_then(|x| *x)
                .or_else(|| custom_table.get(raw_cls).and_then(|x| *x));
            if let Some((target_id, min_conf)) = mapped {
                if score >= min_conf {
                    out_dets.push(RawDetection {
                        target_class_id: target_id,
                        score,
                        x1: get_val(i, 0),
                        y1: get_val(i, 1),
                        x2: get_val(i, 2),
                        y2: get_val(i, 3),
                    });
                }
            }
        }
        return Ok(out_dets);
    }

    let channels_first = if d2 < 5 {
        true
    } else if d1 < 5 {
        false
    } else {
        d1 <= d2
    };
    let (channels, num_anchors) = if channels_first { (d1, d2) } else { (d2, d1) };
    if channels < 5 {
        return Err(format!(
            "Invalid YOLO output channel count {channels} (expected 4 + num_classes >= 5)."
        ));
    }
    let nc = channels - 4;
    let class_map = build_class_mapping(nc, settings, project_classes);

    let active_classes: Vec<(usize, u32, f32)> = class_map
        .into_iter()
        .enumerate()
        .filter_map(|(raw_idx, opt)| opt.map(|(tid, thr)| (raw_idx, tid, thr)))
        .collect();

    if active_classes.is_empty() {
        return Ok(Vec::new());
    }

    let min_any_conf = active_classes
        .iter()
        .map(|(_, _, thr)| *thr)
        .fold(1.0_f32, f32::min);

    let mut dets = Vec::new();
    for a in 0..num_anchors {
        let mut best_target: Option<(u32, f32)> = None;

        for &(raw_c, target_id, min_conf) in &active_classes {
            let score = if channels_first {
                get_val(4 + raw_c, a)
            } else {
                get_val(a, 4 + raw_c)
            };
            if score >= min_conf && score >= min_any_conf {
                if best_target.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best_target = Some((target_id, score));
                }
            }
        }

        if let Some((target_id, score)) = best_target {
            let (cx, cy, w, h) = if channels_first {
                (get_val(0, a), get_val(1, a), get_val(2, a), get_val(3, a))
            } else {
                (get_val(a, 0), get_val(a, 1), get_val(a, 2), get_val(a, 3))
            };
            if w > 1.0 && h > 1.0 {
                dets.push(RawDetection {
                    target_class_id: target_id,
                    score,
                    x1: cx - w * 0.5,
                    y1: cy - h * 0.5,
                    x2: cx + w * 0.5,
                    y2: cy + h * 0.5,
                });
            }
        }
    }

    Ok(dets)
}

fn build_class_mapping(
    nc: usize,
    settings: &YoloSettings,
    project_classes: &[ClassDef],
) -> Vec<Option<(u32, f32)>> {
    let mut table = vec![None; nc];
    if project_classes.is_empty() {
        return table;
    }

    let person_conf = settings.person_conf.clamp(0.05, 0.95);
    let ball_conf = settings.ball_conf.clamp(0.05, 0.95);

    if nc == 80 {
        let person_target = find_person_class_id(project_classes);
        let ball_target = find_ball_class_id(project_classes);

        if settings.person_and_ball_only {
            if let Some(pid) = person_target {
                table[0] = Some((pid, person_conf));
            }
            if let Some(bid) = ball_target {
                table[32] = Some((bid, ball_conf));
            }
            return table;
        }

        for (coco_idx, &coco_name) in COCO_80_NAMES.iter().enumerate() {
            if coco_idx == 0 {
                if let Some(pid) = person_target {
                    table[0] = Some((pid, person_conf));
                    continue;
                }
            }
            if coco_idx == 32 {
                if let Some(bid) = ball_target {
                    table[32] = Some((bid, ball_conf));
                    continue;
                }
            }
            if let Some(matched) = find_matching_project_class(coco_name, project_classes) {
                let thr = if is_ball_name(&matched.name) {
                    ball_conf
                } else {
                    person_conf
                };
                table[coco_idx] = Some((matched.id, thr));
            }
        }
        return table;
    }

    for raw_idx in 0..nc {
        let matched = project_classes
            .iter()
            .find(|c| c.id == raw_idx as u32)
            .or_else(|| project_classes.get(raw_idx));
        if let Some(cls) = matched {
            let thr = if is_ball_name(&cls.name) {
                ball_conf
            } else {
                person_conf
            };
            table[raw_idx] = Some((cls.id, thr));
        }
    }

    table
}

fn find_person_class_id(classes: &[ClassDef]) -> Option<u32> {
    const PERSON_ALIASES: &[&str] = &["player", "players", "person", "pedestrian", "human"];
    for alias in PERSON_ALIASES {
        if let Some(c) = classes
            .iter()
            .find(|c| c.name.trim().eq_ignore_ascii_case(alias))
        {
            return Some(c.id);
        }
    }

    classes
        .iter()
        .find(|c| !is_ball_name(&c.name))
        .or_else(|| classes.first())
        .map(|c| c.id)
}

fn find_ball_class_id(classes: &[ClassDef]) -> Option<u32> {
    classes
        .iter()
        .find(|c| is_ball_name(&c.name))
        .map(|c| c.id)
}

fn is_ball_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "ball" | "sports ball" | "football" | "soccer-ball" | "futsal-ball"
    ) || lower.contains("ball")
}

fn find_matching_project_class<'a>(
    coco_name: &str,
    classes: &'a [ClassDef],
) -> Option<&'a ClassDef> {
    let norm_coco = coco_name.replace('_', " ").to_ascii_lowercase();
    for c in classes {
        let norm_c = c.name.trim().replace('_', " ").to_ascii_lowercase();
        if norm_c == norm_coco
            || (norm_coco == "motorcycle" && norm_c == "motorbike")
            || (norm_coco == "airplane" && norm_c == "aeroplane")
        {
            return Some(c);
        }
    }
    None
}

fn apply_per_class_nms(mut dets: Vec<RawDetection>, iou_threshold: f32) -> Vec<RawDetection> {
    dets.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<RawDetection> = Vec::new();
    for cand in dets {
        let suppressed = kept.iter().any(|k| {
            k.target_class_id == cand.target_class_id && raw_iou(k, &cand) > iou_threshold
        });
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

fn raw_iou(a: &RawDetection, b: &RawDetection) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

pub fn bbox_iou_norm(a: &BBox, b: &BBox) -> f32 {
    let (ax1, ay1, ax2, ay2) = a.corners_norm();
    let (bx1, by1, bx2, by2) = b.corners_norm();
    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = a.area_norm() + b.area_norm() - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::football_7v7_preset;

    #[test]
    fn maps_coco_person_and_ball_and_runs_nms() {
        let classes = football_7v7_preset().classes;
        let settings = YoloSettings::default();

        let mut data = tract_ndarray::Array3::<f32>::zeros((1, 84, 3));

        data[[0, 0, 0]] = 320.0;
        data[[0, 1, 0]] = 320.0;
        data[[0, 2, 0]] = 100.0;
        data[[0, 3, 0]] = 200.0;
        data[[0, 4 + 0, 0]] = 0.88;

        data[[0, 0, 1]] = 324.0;
        data[[0, 1, 1]] = 322.0;
        data[[0, 2, 1]] = 100.0;
        data[[0, 3, 1]] = 200.0;
        data[[0, 4 + 0, 1]] = 0.72;

        data[[0, 0, 2]] = 450.0;
        data[[0, 1, 2]] = 500.0;
        data[[0, 2, 2]] = 20.0;
        data[[0, 3, 2]] = 20.0;
        data[[0, 4 + 32, 2]] = 0.22;

        let dyn_view = data.view().into_dyn();
        let raw = decode_yolo_output(&dyn_view, &settings, &classes).unwrap();
        assert_eq!(raw.len(), 3);

        let nms = apply_per_class_nms(raw, 0.45);
        assert_eq!(nms.len(), 2);
        assert_eq!(nms[0].target_class_id, 1);
        assert_eq!(nms[1].target_class_id, 0);
    }
}
