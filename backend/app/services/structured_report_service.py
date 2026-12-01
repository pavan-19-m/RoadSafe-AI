"""Structured 9-section Accident Image Analysis Report generator grounded strictly in model outputs."""

from ..db.models import ImageAnalysis, ModelRecord


def build_structured_image_report(analysis: ImageAnalysis, model_rec: ModelRecord | None) -> dict:
    pred = analysis.predicted_class
    conf = analysis.confidence
    model_name = model_rec.name if model_rec else "Road Hazard CNN"
    model_ver = f"v{model_rec.version}" if model_rec else "v1"

    if pred == "Pothole":
        vis_obs = [
            f"Road surface texture exhibits localized depression or distress classified as 'Pothole' (confidence {conf:.1%}).",
            "Grad-CAM highlights surface discontinuity regions influencing the CNN score.",
        ]
        factors = [
            {
                "factor": "Surface pavement distress / pothole formation",
                "evidence": "Localized dark/irregular pavement depression highlighted in Grad-CAM",
                "confidence": f"{conf:.1%}",
                "evidence_type": "OBSERVED",
            },
            {
                "factor": "Weather, drainage, or heavy-axle pavement wear",
                "evidence": "Cannot be confirmed from a single static photograph",
                "confidence": "Uncertain",
                "evidence_type": "UNKNOWN",
            },
        ]
        surface_desc = "Pavement distress / pothole indicators detected"
    else:
        vis_obs = [
            f"Road surface appears relatively continuous without dominant pothole distress ('Plain', confidence {conf:.1%}).",
            "Grad-CAM shows distributed background pavement texture activation.",
        ]
        factors = [
            {
                "factor": "Continuous asphalt/roadway surface",
                "evidence": "Uniform pavement texture without prominent pothole features",
                "confidence": f"{conf:.1%}",
                "evidence_type": "OBSERVED",
            },
            {
                "factor": "Driver behavior, traffic speed, or mechanical state",
                "evidence": "Not visible in static road surface imagery",
                "confidence": "Not determinable",
                "evidence_type": "UNKNOWN",
            },
        ]
        surface_desc = "Continuous / plain road surface"

    return {
        "A_incident_overview": {
            "image_id": analysis.id,
            "filename": analysis.original_filename,
            "timestamp": analysis.created_at.isoformat(),
            "model_name": model_name,
            "model_version": model_ver,
            "predicted_class": pred,
            "confidence": conf,
            "probabilities": analysis.probabilities,
            "ground_truth_label": analysis.ground_truth_label,
            "is_correct": analysis.is_correct,
        },
        "B_what_is_visibly_happening": {
            "observations": vis_obs,
            "scope_note": "Observations are strictly bounded to RoadHazardCNN's binary road-surface task (Plain vs Pothole) and do not reconstruct traffic collisions.",
        },
        "C_possible_contributing_factors": factors,
        "D_vehicle_analysis": {
            "supported": False,
            "vehicles_detected": "Not visually determinable (RoadHazardCNN is trained on road-surface Plain vs Pothole imagery, not object-detection vehicle bounding boxes).",
            "damage_severity": "Not applicable to road-surface classifier",
            "repair_cost": "Not estimated",
        },
        "E_occupant_and_people_analysis": {
            "visible_people_count": "Not visually determinable",
            "injury_indicators": "Unknown / Not visually determinable",
            "safety_notice": "RoadSafe AI is not a medical diagnostic tool and never infers occupant injury, consciousness, or fatality from a photograph.",
        },
        "F_road_and_environment": {
            "road_surface": surface_desc,
            "weather_indicators": "Unknown / Not classified by current CNN",
            "lighting": "Unknown / Not classified by current CNN",
            "debris_or_barriers": "Not separately labelled in current binary dataset",
        },
        "G_severity_analysis": {
            "task": "Binary Road Surface Hazard Classification (Plain vs Pothole)",
            "predicted_class": pred,
            "probabilities": analysis.probabilities,
            "model_identity": f"{model_name} ({model_ver})",
            "limitations": "Model is trained on 112 road-surface images and does not predict tabular Minor/Serious/Fatal accident severity.",
        },
        "H_explanation": {
            "method": "Grad-CAM (Gradient-weighted Class Activation Mapping)",
            "target_layer": analysis.target_layer,
            "target_class_explained": analysis.target_class_explained,
            "original_url": f"/api/v1/images/analyses/{analysis.id}/gradcam?kind=original",
            "heatmap_url": f"/api/v1/images/analyses/{analysis.id}/gradcam?kind=heatmap",
            "overlay_url": f"/api/v1/images/analyses/{analysis.id}/gradcam?kind=overlay",
            "limitations": "Grad-CAM highlights spatial regions influencing the CNN class score; it is not causal proof.",
        },
        "I_summary": {
            "observed_summary": f"RoadHazardCNN ({model_ver}) classified '{analysis.original_filename}' as '{pred}' with {conf:.1%} confidence, with spatial attribution computed on layer '{analysis.target_layer}'.",
            "hypotheses_and_unknowns": "Traffic dynamics, vehicle mechanical state, weather causes, and occupant status cannot be determined from this image alone.",
        },
    }
