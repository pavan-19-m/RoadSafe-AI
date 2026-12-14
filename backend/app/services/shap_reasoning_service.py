"""Human-readable natural-language Accident Reasoning Report built from genuine SHAP values."""

from typing import Any, Dict, List, Optional

DRIVER_KEYS = ("age_band_of_driver", "sex_of_driver", "educational_level", "driving_experience", "vehicle_driver_relation")
ROAD_KEYS = ("road_allignment", "road_surface_type", "road_surface_conditions", "types_of_junction", "lanes_or_medians", "lanes", "traffic_signal", "area_accident_occured", "road_type")
ENV_KEYS = ("weather_conditions", "weather", "light_conditions", "lighting", "hour", "hour_sin", "hour_cos", "is_night", "day_of_week", "is_weekend", "visibility")
VEHICLE_KEYS = ("type_of_vehicle", "owner_of_vehicle", "service_year_of_vehicle", "defect_of_vehicle", "number_of_vehicles_involved", "vehicles_involved", "vehicle_count", "multi_vehicle", "vehicle_movement")


def _clean_feature_name(raw_name: str) -> str:
    name = raw_name.replace("num__", "").replace("cat__", "")
    return name.replace("_", " ")


def _extract_original_value(raw_name: str, norm_raw: Dict[str, Any]) -> Any:
    """Matches a transformed feature name (e.g., num__hour, cat__weather_conditions_Raining) back to raw input."""
    if not norm_raw:
        return None
    stripped = raw_name.replace("num__", "").replace("cat__", "")
    if stripped.lower() in norm_raw:
        return norm_raw[stripped.lower()]
    # Match longest raw key prefix for one-hot encoded categorical features
    best_key = None
    for k in norm_raw:
        if stripped.lower().startswith(k + "_"):
            if best_key is None or len(k) > len(best_key):
                best_key = k
    if best_key is not None:
        return norm_raw[best_key]
    return None


def _match_category(feat: str, keys: tuple) -> bool:
    low = feat.lower()
    return any(k in low for k in keys)


def _format_factor_sentence(item: dict, pred_class: str, raw=None) -> str:
    fname = _clean_feature_name(item["feature"])
    val = float(item.get("shap_value", item.get("mean_abs_shap", 0.0)))
    if "shap_value" in item:
        if raw is not None:
            fname += f" = {raw}"
        direction = "increases" if val >= 0 else "decreases"
        if abs(val) < 1e-8:
            return f"Feature '{fname}' had an attribution near zero for '{pred_class}'."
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
    model_version: str = "v1",
) -> dict:
    """
    Converts genuine numerical SHAP values into a structured 8-section (A-H) human-readable report
    without fabricating unobserved factors or claiming causality.
    """
    target_lbl = predicted_severity or "Global Model Behavior"
    top_items = contributions[:8]
    norm_raw = {str(k).strip().lower(): v for k, v in (raw_features or {}).items()}


    main_factors = [
        {
            "feature": _clean_feature_name(it["feature"]),
            "technical_feature": it["feature"],
            "original_value": _extract_original_value(it["feature"], norm_raw),
            "summary": _format_factor_sentence(it, target_lbl, _extract_original_value(it["feature"], norm_raw)),
            "direction": it.get("direction", "global_importance"),
            "raw_value": it.get("shap_value", it.get("mean_abs_shap")),
        }
        for it in top_items
    ]

    increasing_factors = [f for f in main_factors if isinstance(f.get("raw_value"), (int, float)) and f["raw_value"] >= 0 and not is_global]
    decreasing_factors = [f for f in main_factors if isinstance(f.get("raw_value"), (int, float)) and f["raw_value"] < 0 and not is_global]

    def _collect_group(keys: tuple, empty_msg: str) -> List[str]:
        lines: List[str] = []
        for it in contributions:
            if _match_category(it["feature"], keys):
                lines.append(_format_factor_sentence(it, target_lbl, norm_raw.get(it["feature"])))
        if not lines and norm_raw:
            present = [f"{k.replace('_', ' ')}: {norm_raw[k]}" for k in keys if k in norm_raw and norm_raw[k] not in (None, "", "nan")]
            if present:
                lines.append(f"Provided input attributes ({'; '.join(present[:4])}) were supplied. No individual attribution is available for these fields in the stored explanation.")
        return lines if lines else ["No matching feature appears in the sampled summary." if is_global else empty_msg]

    driver_factors = _collect_group(DRIVER_KEYS, "Not available in the input data.")
    road_factors = _collect_group(ROAD_KEYS, "Not available in the input data.")
    env_factors = _collect_group(ENV_KEYS, "Not available in the input data.")
    vehicle_factors = _collect_group(VEHICLE_KEYS, "Not available in the input data.")
    safety_inputs = {key: value for key, value in norm_raw.items() if "helmet" in key or "seatbelt" in key}
    safety_note = (
        "Recorded safety inputs: " + ", ".join(f"{key}: {value}" for key, value in safety_inputs.items())
        if safety_inputs else "Helmet and seatbelt usage: Not available in the input data."
    )

    concise_rationale = (
        f"{model_name} ({explainer}) evaluated the input attributes against the training distribution baseline. "
        + (
            f"The explained class is '{target_lbl}' ({probabilities.get(target_lbl, 0.0):.1%}). "
            f"The highest-probability class is {max(probabilities, key=probabilities.get)}. "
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
            "model_version": model_version,
            "model_type": model_type,
            "scope": "Global Feature Attribution" if is_global else "Individual Prediction Reasoning",
        },
        "B_main_factors_influencing_prediction": {
            "concise_rationale": concise_rationale,
            "factors": main_factors,
            "increasing_factors": increasing_factors,
            "decreasing_factors": decreasing_factors,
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
