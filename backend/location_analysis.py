"""
Accident Location, Hotspot, and Spatial Pattern Analysis.

Analyzes recorded geographic coordinates and regional accident concentrations from
the verified Indian Road Accident dataset (covering major urban centers like Bengaluru,
Pune, Mumbai, Delhi, Chennai, Hyderabad, and Chandigarh).
"""

import pandas as pd
import numpy as np


def analyze_accident_hotspots(df: pd.DataFrame, top_n: int = 10) -> dict:
    """
    Computes spatial distribution, high-incident city rankings,
    and road type severity profiles across geographic coordinates.
    """
    df_clean = df.copy()
    df_clean.columns = [c.strip().lower() for c in df_clean.columns]

    # City-wise distribution
    city_stats = []
    if "city" in df_clean.columns:
        grouped = df_clean.groupby("city")
        for city, group in grouped:
            total = len(group)
            sev_counts = group["accident_severity"].astype(str).str.lower().value_counts()
            fatal = int(sev_counts.get("fatal", 0))
            serious = int(sev_counts.get("major", 0) + sev_counts.get("serious", 0))
            minor = int(sev_counts.get("minor", 0))

            mean_lat = float(group["latitude"].mean()) if "latitude" in group.columns else 0.0
            mean_lng = float(group["longitude"].mean()) if "longitude" in group.columns else 0.0

            city_stats.append({
                "city": city,
                "total_accidents": total,
                "fatal": fatal,
                "serious": serious,
                "minor": minor,
                "fatal_rate_pct": round((fatal / total) * 100, 1) if total > 0 else 0,
                "latitude": round(mean_lat, 4),
                "longitude": round(mean_lng, 4)
            })

    city_stats.sort(key=lambda x: x["total_accidents"], reverse=True)

    # Road corridor hotspots
    corridors = []
    if "road_type" in df_clean.columns and "city" in df_clean.columns:
        grouped_corr = df_clean.groupby(["city", "road_type"])
        for (city, rtype), group in grouped_corr:
            total = len(group)
            fatal = int(group["accident_severity"].astype(str).str.lower().eq("fatal").sum())
            if total >= 50:
                corridors.append({
                    "corridor": f"{city} – {rtype.capitalize()}",
                    "city": city,
                    "road_type": rtype.capitalize(),
                    "total": total,
                    "fatal_count": fatal,
                    "fatal_rate_pct": round((fatal / total) * 100, 1)
                })

    corridors.sort(key=lambda x: x["fatal_rate_pct"], reverse=True)

    return {
        "city_hotspots": city_stats[:top_n],
        "high_risk_corridors": corridors[:top_n],
        "total_locations_analyzed": len(city_stats) if city_stats else len(df_clean),
        "total_records_mapped": len(df_clean),
        "disclaimer": (
            "Location analysis reflects historical accident density in the dataset. "
            "It serves as a macro-level infrastructure planning guide and does NOT indicate live or real-time danger."
        )
    }
