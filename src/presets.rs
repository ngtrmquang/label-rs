use crate::model::{ClassDef, ClassPreset};

pub const DISTINCT_PALETTE: [[u8; 3]; 20] = [
    [204, 255, 0],
    [230, 0, 92],
    [217, 0, 255],
    [59, 130, 246],
    [34, 197, 94],
    [249, 115, 22],
    [6, 182, 212],
    [239, 68, 68],
    [168, 85, 247],
    [234, 179, 8],
    [20, 184, 166],
    [244, 63, 94],
    [99, 102, 241],
    [132, 204, 22],
    [236, 72, 153],
    [14, 165, 233],
    [245, 158, 11],
    [16, 185, 129],
    [139, 92, 246],
    [251, 146, 60],
];

#[inline]
pub fn palette_color(index: usize) -> [u8; 3] {
    DISTINCT_PALETTE[index % DISTINCT_PALETTE.len()]
}

pub fn builtin_presets() -> Vec<ClassPreset> {
    vec![
        futsal_preset(),
        football_7v7_preset(),
        traffic_preset(),
        coco_80_preset(),
    ]
}

pub fn futsal_preset() -> ClassPreset {
    ClassPreset {
        name: "Futsal (4 classes)".to_string(),
        builtin: true,
        classes: vec![
            ClassDef::new(0, "ball", [204, 255, 0]),
            ClassDef::new(1, "goalkeeper", [230, 0, 92]),
            ClassDef::new(2, "player", [217, 0, 255]),
            ClassDef::new(3, "referee", [59, 130, 246]),
        ],
    }
}

pub fn football_7v7_preset() -> ClassPreset {
    ClassPreset {
        name: "Football 7v7 / 11v11 (4 classes)".to_string(),
        builtin: true,
        classes: vec![
            ClassDef::new(0, "ball", [255, 215, 0]),
            ClassDef::new(1, "player", [59, 130, 246]),
            ClassDef::new(2, "goalkeeper", [34, 197, 94]),
            ClassDef::new(3, "referee", [239, 68, 68]),
        ],
    }
}

pub fn traffic_preset() -> ClassPreset {
    let names = [
        "car",
        "motorbike",
        "bus",
        "truck",
        "bicycle",
        "pedestrian",
        "traffic_light",
        "traffic_sign",
    ];
    let colors = [
        [59, 130, 246],
        [204, 255, 0],
        [249, 115, 22],
        [168, 85, 247],
        [6, 182, 212],
        [230, 0, 92],
        [34, 197, 94],
        [239, 68, 68],
    ];
    ClassPreset {
        name: "Traffic / Street (8 classes)".to_string(),
        builtin: true,
        classes: names
            .iter()
            .enumerate()
            .map(|(i, n)| ClassDef::new(i as u32, *n, colors[i]))
            .collect(),
    }
}

pub fn coco_80_preset() -> ClassPreset {
    const COCO_NAMES: [&str; 80] = [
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

    ClassPreset {
        name: "COCO-80 (Standard YOLO)".to_string(),
        builtin: true,
        classes: COCO_NAMES
            .iter()
            .enumerate()
            .map(|(i, name)| ClassDef::new(i as u32, *name, palette_color(i)))
            .collect(),
    }
}
