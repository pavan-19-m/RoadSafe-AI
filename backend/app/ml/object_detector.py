"""High-accuracy COCO-pretrained Vehicle & Person Object Detection using FasterRCNN-ResNet50-FPN-v2."""

import io
from math import isfinite
from functools import lru_cache
from typing import Dict, List
from PIL import Image, ImageDraw
import torch
import torchvision.transforms.functional as TF
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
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


def _iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-6)


@lru_cache
def _load_detector():
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    model.eval()
    return model, weights.meta["categories"]


def detect_road_objects(pil_img: Image.Image, score_threshold: float = 0.55) -> dict:
    model, categories = _load_detector()
    rgb = pil_img.convert("RGB")
    img_w, img_h = rgb.size
    tensor = TF.to_tensor(rgb)

    with torch.no_grad():
        outputs = model([tensor])[0]

    raw_candidates: List[dict] = []
    for box, lbl_idx, score in zip(
        outputs["boxes"].cpu().tolist(),
        outputs["labels"].cpu().tolist(),
        outputs["scores"].cpu().tolist(),
    ):
        if not isfinite(score) or not all(isfinite(value) for value in box) or score < score_threshold:
            continue
        cls_name = categories[lbl_idx] if lbl_idx < len(categories) else "unknown"
        if cls_name not in ROAD_RELEVANT_CLASSES:
            continue
        raw_candidates.append({
            "label": cls_name,
            "confidence": round(float(score), 4),
            "bbox": [round(float(v), 1) for v in box],
        })

    # Deduplicate overlapping vehicle detections (e.g. crushed car front misread as motorcycle)
    raw_candidates.sort(key=lambda d: d["confidence"], reverse=True)
    detections: List[dict] = []
    for cand in raw_candidates:
        if cand["label"] in VEHICLE_CLASSES:
            if any(d["label"] in VEHICLE_CLASSES and _iou(d["bbox"], cand["bbox"]) > 0.45 for d in detections):
                continue
        detections.append(cand)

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
    person_postures: List[str] = []

    annotated = rgb.copy()
    draw = ImageDraw.Draw(annotated)

    for det in detections:
        cls_name = det["label"]
        score = det["confidence"]
        x1, y1, x2, y2 = det["bbox"]

        if cls_name in VEHICLE_CLASSES:
            counts["vehicles_total"] += 1
            counts[cls_name] += 1
        elif cls_name == "person":
            counts["people"] += 1
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            if bw > bh * 1.35:
                person_postures.append(f"Person box ({score:.0%}) shows horizontal/fallen posture on/near roadway")
            else:
                person_postures.append(f"Person box ({score:.0%}) shows upright/seated posture")
        else:
            counts["traffic_control"] += 1

        cx = (x1 + x2) / 2.0 / max(img_w, 1)
        det["region"] = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")

        color = "#E04F45" if cls_name in VEHICLE_CLASSES else "#38BDF8"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 4, max(0, y1 - 14)), f"{cls_name} {score:.0%}", fill=color)

    buf = io.BytesIO()
    annotated.save(buf, format="PNG")

    return {
        "model_name": "FasterRCNN-ResNet50-FPN-v2",
        "pretrained_dataset": "COCO 2017",
        "score_threshold": score_threshold,
        "detections": detections,
        "counts": counts,
        "person_postures": person_postures,
        "annotated_png": buf.getvalue(),
        "limitations": (
            "COCO ResNet50-FPN-v2 identifies vehicles, people, and traffic signs with spatial bounding boxes "
            "but does not detect vehicle damage parts, helmets, seatbelts, or debris."
        ),
    }
