"""Human-readable natural-language Accident Reasoning Report built from genuine SHAP values."""

from typing import Any, Dict, List, Optional

DRIVER_KEYS = ("age_band_of_driver", "sex_of_driver", "educational_level", "driving_experience", "vehicle_driver_relation")
ROAD_KEYS = ("road_allignment", "road_surface_type", "road_surface_conditions", "types_of_junction", "lanes_or_medians", "area_accident_occured", "road_type")
ENV_KEYS = ("weather_conditions", "weather", "light_conditions", "lighting", "hour", "hour_sin", "hour_cos", "is_night", "day_of_week", "is_weekend", "visibility")
VEHICLE_KEYS = ("type_of_vehicle", "owner_of_vehicle", "service_year_of_vehicle", "defect_of_vehicle", "number_of_vehicles_involved", "multi_vehicle", "vehicle_movement")


def _clean_feature_name(raw_name: str) -> str:
    name = raw_name.replace("num__", "").replace("cat__", "")
    return name.replace("_", " ")


def _match_category(feat: str, keys: tuple) -> bool:
    low = feat.lower()
    return any(k in low for k in keys)


def _format_factor_sentence(item: dict, pred_class: str) -> str:
    fname = _clean_feature_name(item["feature"])
    val = float(item.get("shap_value", item.get("mean_abs_shap", 0.0)))
    if "shap_value" in item:
        direction = "increases" if val >= 0 else "decreases"
        return (
            f"Feature '{fname}' {direction} the model's predicted likelihood of '{pred_class}' "
            f"relative to the training baseline (SHAP contribution: {val:+.4f})."
        )
    pct = item.get("importance_pct", 0.0)
    return f"Feature '{fname}' accounts for {pct:.2f}% of overall model attribution across sampled records."


def build_shap_reasoning_report(
    model_name: str,
    model_type: str,
    explainer: str,
    predicted_severity: Optional[str],
    probabilities: Optional[Dict[str, float]],
    contributions: List[dict],
    raw_features: Optional[Dict[str, Any]] = None,
    is_global: bool = False,
) -> dict:
    """
    Converts genuine numerical SHAP values into a structured 8-section (A-H) human-readable report
    without fabricating unobserved factors or claiming causality.
    """
    target_lbl = predicted_severity or "Global Model Behavior"
    top_items = contributions[:8]

    main_factors = [
        {
            "feature": _clean_feature_name(it["feature"]),
            "summary": _format_factor_sentence(it, target_lbl),
            "direction": it.get("direction", "global_importance"),
            "raw_value": it.get("shap_value", it.get("mean_abs_shap")),
        }
        for it in top_items
    ]

    norm_raw = {str(k).strip().lower(): v for k, v in (raw_features or {}).items()}

    def _collect_group(keys: tuple, empty_msg: str) -> List[str]:
        lines: List[str] = []
        for it in contributions[:15]:
            if _match_category(it["feature"], keys):
                lines.append(_format_factor_sentence(it, target_lbl))
        if not lines and norm_raw:
            present = [f"{k.replace('_', ' ')}: {norm_raw[k]}" for k in keys if k in norm_raw and norm_raw[k] not in (None, "", "nan")]
            if present:
                lines.append(f"Provided input attributes ({'; '.join(present[:4])}) had low/zero marginal SHAP shift on this prediction.")
        return lines if lines else [empty_msg]

    driver_factors = _collect_group(DRIVER_KEYS, "Not available in the input data.")
    road_factors = _collect_group(ROAD_KEYS, "Not available in the input data.")
    env_factors = _collect_group(ENV_KEYS, "Not available in the input data.")
    vehicle_factors = _collect_group(VEHICLE_KEYS, "Not available in the input data.")
    safety_note = (
        "Helmet and seatbelt usage: Not available in the input data (the Addis Ababa RTA schema does not record "
        "helmet or seatbelt compliance, so RoadSafe AI never assumes safety-gear usage)."
    )

    concise_rationale = (
        f"{model_name} ({explainer}) evaluated the input attributes against the training distribution baseline. "
        + (
            f"It assigned '{target_lbl}' with highest probability ({probabilities.get(target_lbl, 0.0):.1%}) "
            if predicted_severity and probabilities
            else "Global attribution summarizes average feature sensitivity across sampled records. "
        )
        + (
            f"The strongest statistical driver in this output was '{_clean_feature_name(top_items[0]['feature'])}'."
            if top_items
            else ""
        )
    )

    return {
        "A_predicted_severity": {
            "predicted_class": target_lbl,
            "probabilities": probabilities or {},
            "model_name": model_name,
            "model_type": model_type,
            "scope": "Global Feature Attribution" if is_global else "Individual Prediction Reasoning",
        },
        "B_main_factors_influencing_prediction": {
            "concise_rationale": concise_rationale,
            "factors": main_factors,
        },
        "C_driver_related_factors": driver_factors,
        "D_road_related_factors": road_factors,
        "E_environmental_factors": env_factors,
        "F_vehicle_and_safety_factors": {
            "vehicle_factors": vehicle_factors,
            "safety_equipment_factors": [safety_note],
        },
        "G_what_the_model_cannot_determine": [
            "SHAP explains statistical model behavior relative to a background baseline; it does not establish actual accident causation.",
            "The model cannot determine speeding, alcohol/intoxication, driver distraction, negligence, or unrecorded road defects.",
            "Model probabilities are not guarantees of individual real-world medical outcomes.",
        ],
        "H_technical_explanation": {
            "explainer": explainer,
            "raw_shap_values": contributions,
        },
    }
