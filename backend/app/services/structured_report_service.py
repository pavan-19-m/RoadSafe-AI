"""Evidence-based 6-section (A-F) Structured Accident Investigation Report grounded strictly in actual models."""

from typing import Optional
from ..db.models import ImageAnalysis, ModelRecord

UNABLE = "Unable to determine from available evidence."


def build_structured_image_report(
    analysis: ImageAnalysis,
    model_rec: Optional[ModelRecord],
    object_detection: Optional[dict] = None,
    task_type: str = "accident_scene",
) -> dict:
    pred = analysis.predicted_class
    conf = analysis.confidence
    model_name = model_rec.name if model_rec else ("Accident Scene CNN" if task_type == "accident_scene" else "Road Hazard CNN")
    model_ver = f"v{model_rec.version}" if model_rec else "v1"

    det_counts = (object_detection or {}).get("counts", {})
    detections = (object_detection or {}).get("detections", [])
    person_postures = (object_detection or {}).get("person_postures", [])
    road_surface_check = (object_detection or {}).get("road_surface_check")
    veh_total = det_counts.get("vehicles_total", 0)
    people_total = det_counts.get("people", 0)
    veh_breakdown = [
        f"{k}: {det_counts[k]}"
        for k in ("car", "motorcycle", "bus", "truck", "bicycle")
        if det_counts.get(k, 0) > 0
    ]

    if veh_total > 0:
        veh_finding = {
            "text": f"Detected {veh_total} vehicle(s) ({', '.join(veh_breakdown)}) via FasterRCNN-ResNet50-FPN-v2.",
            "tag": "MODEL DETECTED",
        }
    elif object_detection is not None:
        veh_finding = {
            "text": "No vehicles exceeded the 55% COCO FasterRCNN-ResNet50-FPN-v2 detection threshold.",
            "tag": "MODEL DETECTED",
        }
    else:
        veh_finding = {"text": UNABLE, "tag": "UNKNOWN"}

    if people_total > 0:
        posture_note = f" ({'; '.join(person_postures[:2])})" if person_postures else ""
        ppl_finding = {
            "text": f"Detected {people_total} visible person(s){posture_note}.",
            "tag": "MODEL DETECTED",
        }
    elif object_detection is not None:
        ppl_finding = {
            "text": "No people exceeded the 55% COCO FasterRCNN-ResNet50-FPN-v2 detection threshold.",
            "tag": "MODEL DETECTED",
        }
    else:
        ppl_finding = {"text": UNABLE, "tag": "UNKNOWN"}

    if task_type == "road_surface":
        scene_summary = f"Road surface classified as '{pred}' ({conf:.1%} confidence) by RoadHazardCNN ({model_ver})."
        road_cond = {"text": f"Road surface condition classified as '{pred}' ({conf:.1%}).", "tag": "MODEL DETECTED"}
        damage_area = "Not applicable (RoadHazardCNN classifies Plain vs Pothole road surface only)."
    else:
        scene_summary = f"Traffic scene classified as '{pred}' ({conf:.1%} confidence) by AccidentSceneCNN ({model_ver}, ResNet18)."
        if road_surface_check:
            road_cond = {
                "text": f"Secondary {road_surface_check['model_name']} classified visible pavement as '{road_surface_check['predicted_class']}' ({road_surface_check['confidence']:.1%}).",
                "tag": "MODEL DETECTED",
            }
        else:
            road_cond = {"text": UNABLE, "tag": "UNKNOWN"}
        damage_area = (
            "Scene-level accident indicators detected by ResNet18, but part-level vehicle damage localization "
            "(e.g., bumper/windshield dent segmentation) is not supported by a trained part-damage model."
        )

    return {
        "A_incident_image_overview": {
            "image_id": analysis.id,
            "filename": analysis.original_filename,
            "timestamp": analysis.created_at.isoformat(),
            "task_type": task_type,
            "model_name": model_name,
            "model_version": model_ver,
            "predicted_class": pred,
            "model_confidence": conf,
            "probabilities": analysis.probabilities,
            "gradcam_target_layer": analysis.target_layer,
            "gradcam_target_class": analysis.target_class_explained,
            "ground_truth_label": analysis.ground_truth_label,
            "is_correct": analysis.is_correct,
            "summary": scene_summary,
        },
        "B_what_is_visibly_happening": {
            "vehicles": veh_finding,
            "visible_damage": {
                "text": (
                    f"AccidentSceneCNN classified scene as '{pred}' ({conf:.1%}); Grad-CAM highlights influential regions."
                    if task_type == "accident_scene"
                    else UNABLE
                ),
                "tag": "MODEL DETECTED" if task_type == "accident_scene" else "UNKNOWN",
            },
            "debris": {"text": UNABLE + " (No trained debris detector integrated.)", "tag": "UNKNOWN"},
            "road_conditions": road_cond,
            "visible_people": ppl_finding,
            "environmental_conditions": {"text": UNABLE + " (No weather/lighting classifier integrated.)", "tag": "UNKNOWN"},
        },
        "C_vehicle_damage": {
            "affected_vehicle": (
                f"{veh_total} vehicle(s) detected ({', '.join(veh_breakdown)})"
                if veh_total > 0
                else UNABLE
            ),
            "visible_damaged_area": damage_area,
            "damage_category": "Not supported (no trained multi-class vehicle damage severity model integrated).",
            "tag": "MODEL DETECTED" if veh_total > 0 else "UNKNOWN",
        },
        "D_safety_indicators": {
            "helmet_visibility_and_detection": "Not supported: no validated helmet detection model or labeled dataset is integrated.",
            "seatbelt_visibility_and_detection": "Not supported: no validated seatbelt detection model or labeled dataset is integrated.",
            "visible_safety_evidence": (
                f"Detected {det_counts.get('traffic_control', 0)} traffic control object(s) (traffic light / stop sign)."
                if det_counts.get("traffic_control", 0) > 0
                else UNABLE
            ),
        },
        "E_possible_contributing_factors": [
            {"category": "Driver-related", "statement": UNABLE, "tag": "UNKNOWN"},
            {
                "category": "Road-related",
                "statement": (
                    "Surface distress (Pothole) detected by RoadHazardCNN."
                    if task_type == "road_surface" and pred == "Pothole"
                    else UNABLE
                ),
                "tag": "POSSIBLE" if (task_type == "road_surface" and pred == "Pothole") else "UNKNOWN",
            },
            {
                "category": "Vehicle-related",
                "statement": (
                    "Multi-vehicle traffic presence observed via COCO object detection."
                    if veh_total >= 2
                    else UNABLE
                ),
                "tag": "POSSIBLE" if veh_total >= 2 else "UNKNOWN",
            },
            {"category": "Environmental", "statement": UNABLE, "tag": "UNKNOWN"},
            {"category": "Safety-related", "statement": UNABLE, "tag": "UNKNOWN"},
        ],
        "F_unknown_or_unverifiable_information": {
            "actual_accident_cause": UNABLE,
            "driver_negligence": UNABLE,
            "speed": UNABLE,
            "intoxication": UNABLE,
            "hidden_injuries": UNABLE,
            "medical_condition": UNABLE,
            "occupant_count_inside_vehicles": UNABLE + " (COCO detects externally visible people only, not hidden occupants.)",
        },
        "object_detections": detections,
        "gradcam_urls": {
            "original_url": f"/api/v1/images/analyses/{analysis.id}/gradcam?kind=original",
            "heatmap_url": f"/api/v1/images/analyses/{analysis.id}/gradcam?kind=heatmap",
            "overlay_url": f"/api/v1/images/analyses/{analysis.id}/gradcam?kind=overlay",
            "annotated_url": f"/api/v1/images/analyses/{analysis.id}/gradcam?kind=annotated",
        },
    }
