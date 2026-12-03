"""Evidence-based 9-section Accident Image Investigation Report grounded strictly in model outputs."""

from ..db.models import ImageAnalysis, ModelRecord

UNABLE = "Unable to determine from available evidence."


def build_structured_image_report(analysis: ImageAnalysis, model_rec: ModelRecord | None) -> dict:
    pred = analysis.predicted_class
    conf = analysis.confidence
    model_name = model_rec.name if model_rec else "Road Hazard CNN"
    model_ver = f"v{model_rec.version}" if model_rec else "v1"

    if pred == "Pothole":
        vis_obs = [
            f"Road surface texture exhibits localized depression or pavement distress classified as 'Pothole' (model confidence {conf:.1%}).",
            "Grad-CAM highlights spatial surface discontinuities on convolutional layer conv4 influencing the CNN score.",
        ]
        factors = [
            {
                "factor": "Localized pavement distress / pothole formation",
                "evidence": "Surface irregularity highlighted in Grad-CAM conv4 activation map",
                "confidence": f"{conf:.1%}",
                "evidence_type": "OBSERVED",
            },
            {
                "factor": "Potential surface hazard for passing vehicles",
                "evidence": "Pavement discontinuity can affect tire traction or steering stability",
                "confidence": "Cautious interpretation",
                "evidence_type": "INFERRED",
            },
            {
                "factor": "Actual crash causation, vehicle speed, driver state, or weather trigger",
                "evidence": UNABLE,
                "confidence": "Unknown",
                "evidence_type": "UNKNOWN",
            },
        ]
        surface_desc = "Pavement distress / pothole indicators observed"
    else:
        vis_obs = [
            f"Road surface appears continuous without dominant pothole distress ('Plain', model confidence {conf:.1%}).",
            "Grad-CAM shows distributed background pavement texture activation on layer conv4.",
        ]
        factors = [
            {
                "factor": "Continuous asphalt/roadway surface",
                "evidence": "Uniform pavement texture without prominent pothole distress",
                "confidence": f"{conf:.1%}",
                "evidence_type": "OBSERVED",
            },
            {
                "factor": "Driver behavior, speed, intoxication, or mechanical failure",
                "evidence": UNABLE,
                "confidence": "Unknown",
                "evidence_type": "UNKNOWN",
            },
        ]
        surface_desc = "Continuous / plain road surface observed"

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
            "scope_note": "Strictly bounded to RoadHazardCNN's binary road-surface task (Plain vs Pothole). Does not reconstruct traffic collisions.",
        },
        "C_possible_contributing_factors": factors,
        "D_vehicle_analysis": {
            "supported": False,
            "vehicle_types_and_count": UNABLE,
            "visible_vehicle_damage": UNABLE,
            "repair_cost": "Not estimated",
        },
        "E_occupant_and_people_analysis": {
            "visible_people_count": UNABLE,
            "visible_safety_equipment": UNABLE,
            "injury_indicators": UNABLE,
            "safety_notice": "RoadSafe AI is not a medical diagnostic tool and never infers occupant injury, death, consciousness, or events outside the camera frame.",
        },
        "F_road_and_environment": {
            "road_surface": surface_desc,
            "debris_or_obstacles": UNABLE,
            "lighting_and_weather": UNABLE,
        },
        "G_severity_analysis": {
            "task": "Binary Road Surface Hazard Classification (Plain vs Pothole)",
            "predicted_class": pred,
            "probabilities": analysis.probabilities,
            "model_identity": f"{model_name} ({model_ver})",
            "limitations": "This CNN does not predict Minor, Serious, or Fatal accident severity.",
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
            "observed_summary": f"RoadHazardCNN ({model_ver}) classified '{analysis.original_filename}' as '{pred}' ({conf:.1%} confidence) with genuine Grad-CAM attribution on layer '{analysis.target_layer}'.",
            "hypotheses_and_unknowns": "Vehicle count, damage severity, occupant count, safety equipment, injuries, and crash causation are marked unable to determine from available evidence.",
        },
    }
