"""COCO-pretrained Vehicle & Person Object Detection using FasterRCNN-MobileNetV3-FPN."""

import io
from functools import lru_cache
from typing import Dict, List
from PIL import Image, ImageDraw
import torch
import torchvision.transforms.functional as TF
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)

ROAD_RELEVANT_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
}

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}


@lru_cache
def _load_detector():
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights)
    model.eval()
    return model, weights.meta["categories"]


def detect_road_objects(pil_img: Image.Image, score_threshold: float = 0.45) -> dict:
    model, categories = _load_detector()
    tensor = TF.to_tensor(pil_img.convert("RGB"))

    with torch.no_grad():
        outputs = model([tensor])[0]

    detections: List[dict] = []
    counts: Dict[str, int] = {
        "vehicles_total": 0,
        "people": 0,
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
        "bicycle": 0,
        "traffic_control": 0,
    }

    annotated = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    boxes = outputs["boxes"].cpu().tolist()
    labels = outputs["labels"].cpu().tolist()
    scores = outputs["scores"].cpu().tolist()

    for box, lbl_idx, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue
        cls_name = categories[lbl_idx] if lbl_idx < len(categories) else "unknown"
        if cls_name not in ROAD_RELEVANT_CLASSES:
            continue

        x1, y1, x2, y2 = [round(float(v), 1) for v in box]
        detections.append({
            "label": cls_name,
            "confidence": round(float(score), 4),
            "bbox": [x1, y1, x2, y2],
        })

        if cls_name in VEHICLE_CLASSES:
            counts["vehicles_total"] += 1
            counts[cls_name] += 1
        elif cls_name == "person":
            counts["people"] += 1
        else:
            counts["traffic_control"] += 1

        color = "#E04F45" if cls_name in VEHICLE_CLASSES else "#38BDF8"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1 + 3, max(0, y1 - 12)), f"{cls_name} {score:.0%}", fill=color)

    buf = io.BytesIO()
    annotated.save(buf, format="PNG")

    return {
        "model_name": "FasterRCNN-MobileNetV3-Large-320-FPN",
        "pretrained_dataset": "COCO 2017",
        "score_threshold": score_threshold,
        "detections": detections,
        "counts": counts,
        "annotated_png": buf.getvalue(),
        "limitations": (
            "COCO object detector identifies object categories (vehicles, people, traffic signs) "
            "but does not detect vehicle damage, helmets, seatbelts, or debris."
        ),
    }
