"""Dataset ingestion, validation, preview, quality analysis, and real EDA service."""

import csv
import hashlib
import io
import uuid
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.exceptions import AppError, NotFoundError
from ..db.models import Dataset, DatasetVersion
from ..ml.schema_mapping import CsvMapping
from ..ml.preprocessing import LABEL_MAPPING, REVERSE_LABEL_MAPPING, clean_and_validate_dataframe, parse_hour_column
from ..security.upload_security import sanitize_filename, validate_csv_upload
from ..storage.factory import get_storage
from .audit_service import log_audit_event


LEGACY_SYNTHETIC_SHA256 = "0bdff15194ac009a8956b20a41bccb5dc2c7d3c4d7baaab8732dc7ff693b100a"


def dataset_source_kind(dataset: Dataset) -> str:
    if dataset.is_synthetic or dataset.file_hash == LEGACY_SYNTHETIC_SHA256:
        return "synthetic"
    return dataset.quality_summary.get("source_kind", "unknown")


def _sniff_delimiter(sample_text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


def _parse_csv_bytes(content: bytes, nrows: Optional[int] = None) -> pd.DataFrame:
    if b"\x00" in content[:65536]:
        raise AppError("Malformed CSV: binary or null bytes detected in payload.", status_code=400)
    sample_bytes = content[:16384]
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            sample_text = sample_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
        delim = _sniff_delimiter(sample_text)
        try:
            df = pd.read_csv(
                io.BytesIO(content),
                encoding=enc,
                sep=delim,
                engine="c",
                low_memory=False,
                nrows=nrows,
            )
            if len(df.columns) >= 1:
                return df
        except pd.errors.ParserError as exc:
            raise AppError(
                "Malformed CSV syntax: invalid quoting or inconsistent record fields.",
                status_code=400,
            ) from exc
        except UnicodeDecodeError:
            continue
        except Exception:
            try:
                df = pd.read_csv(
                    io.BytesIO(content),
                    encoding=enc,
                    sep=None,
                    engine="python",
                    nrows=nrows,
                )
                if len(df.columns) >= 1:
                    return df
            except pd.errors.ParserError as exc:
                raise AppError(
                    "Malformed CSV syntax: invalid quoting or inconsistent record fields.",
                    status_code=400,
                ) from exc
            except Exception:
                continue
    raise AppError("Unable to parse CSV file. Ensure valid delimiter and UTF-8/Latin-1 encoding.", status_code=400)


def ingest_dataset_bytes(
    db: Session,
    owner_id: str,
    filename: str,
    content: bytes,
    name: str,
    description: Optional[str] = None,
    source: Optional[str] = None,
    source_url: Optional[str] = None,
    license_name: Optional[str] = None,
    target_column: Optional[str] = None,
    is_synthetic: bool = False,
    mapping: CsvMapping | None = None,
    source_kind: str = "unknown",
) -> Dataset:
    validate_csv_upload(filename, content)
    df = _parse_csv_bytes(content)

    settings = get_settings()
    if len(df.columns) > settings.MAX_DATASET_COLUMNS:
        raise AppError(f"Dataset exceeds max column limit ({settings.MAX_DATASET_COLUMNS})", status_code=413)
    if len(df) > settings.MAX_DATASET_ROWS:
        raise AppError(f"Dataset exceeds max row limit ({settings.MAX_DATASET_ROWS})", status_code=413)

    try:
        mapped = mapping.apply(df) if mapping else None
        if mapped is not None:
            if "__target__" not in mapped or mapped["__target__"].isna().any():
                raise ValueError("Every labelled training row must have a compatible mapped target")
            mapped["accident_severity"] = mapped.pop("__target__").map(REVERSE_LABEL_MAPPING)
        _, quality = clean_and_validate_dataframe(mapped if mapped is not None else df, target_column=target_column)
        quality["source_kind"] = "synthetic" if is_synthetic else source_kind
    except ValueError as exc:
        raise AppError(str(exc), status_code=400)

    file_hash = hashlib.sha256(content).hexdigest()
    safe_name = sanitize_filename(filename)
    storage_key = f"datasets/{uuid.uuid4().hex}/{safe_name}"
    get_storage().put_bytes(storage_key, content, content_type="text/csv")

    if file_hash == LEGACY_SYNTHETIC_SHA256:
        is_synthetic = True
        quality["source_kind"] = "synthetic"

    col_schema = {str(c).strip().lower(): str(df[c].dtype) for c in df.columns}
    ds = Dataset(
        name=name.strip() or safe_name,
        description=description,
        source=source,
        source_url=source_url,
        license=license_name,
        file_path=storage_key,
        file_hash=file_hash,
        file_size=len(content),
        row_count=len(df),
        column_count=len(df.columns),
        column_schema=col_schema,
        target_column=quality["target_column"],
        selected_features=quality["selected_features"],
        quality_summary=quality,
        is_synthetic=is_synthetic,
        status="VALIDATED",
        owner_id=owner_id,
    )
    db.add(ds)
    db.flush()

    ver = DatasetVersion(
        dataset_id=ds.id,
        version=1,
        file_hash=file_hash,
        preprocessing_config={"selected_features": quality["selected_features"],
                              "mapping": mapping.model_dump() if mapping else None},
        split_summary={},
    )
    db.add(ver)
    db.commit()
    db.refresh(ds)
    log_audit_event(db, "DATASET_UPLOAD", "dataset", user_id=owner_id, resource_id=ds.id, details={"rows": len(df)})
    return ds


def load_dataset_dataframe(ds: Dataset) -> pd.DataFrame:
    raw = get_storage().get_bytes(ds.file_path)
    return _parse_csv_bytes(raw)


def get_dataset_or_404(db: Session, dataset_id: str) -> Dataset:
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise NotFoundError("Dataset not found")
    return ds


def get_dataset_preview(db: Session, dataset_id: str, limit: int = 25, offset: int = 0) -> dict:
    ds = get_dataset_or_404(db, dataset_id)
    raw = get_storage().get_bytes(ds.file_path)
    df = _parse_csv_bytes(raw, nrows=offset + limit)
    slice_df = df.iloc[offset : offset + limit].fillna("")
    return {
        "dataset_id": ds.id,
        "total_rows": ds.row_count or len(df),
        "columns": list(df.columns),
        "records": slice_df.to_dict(orient="records"),
    }


def compute_dataset_eda(db: Session, dataset_id: str, feature: Optional[str] = None) -> dict:
    ds = get_dataset_or_404(db, dataset_id)
    df_raw = load_dataset_dataframe(ds)
    version = db.query(DatasetVersion).filter_by(dataset_id=ds.id).order_by(DatasetVersion.version.desc()).first()
    mapping = version.preprocessing_config.get("mapping") if version else None
    if mapping:
        df_raw = CsvMapping.model_validate(mapping).apply(df_raw)
        df_raw["accident_severity"] = df_raw.pop("__target__").map(REVERSE_LABEL_MAPPING)
    df_clean, quality = clean_and_validate_dataframe(df_raw, target_column=ds.target_column)
    df_clean["severity_label"] = df_clean["__target__"].map(REVERSE_LABEL_MAPPING)

    # Severity distribution
    sev_counts = df_clean["severity_label"].value_counts()
    total = len(df_clean) or 1
    severity_dist = [
        {
            "severity": lbl,
            "count": int(sev_counts.get(lbl, 0)),
            "percentage": round(float(sev_counts.get(lbl, 0) / total * 100.0), 2),
        }
        for lbl in ["Minor", "Serious", "Fatal"]
    ]

    # Missingness per column
    missing_chart = [
        {"column": col, "missing_count": cnt, "missing_pct": round(cnt / max(quality["initial_rows"], 1) * 100.0, 2)}
        for col, cnt in quality["missing_per_column"].items()
        if cnt > 0
    ]

    # Cross-tabulations for key categorical/temporal features
    df_eda = parse_hour_column(df_clean)
    candidate_dims = [
        c for c in [
            feature,
            "weather_conditions", "weather",
            "road_surface_type", "road_type",
            "light_conditions", "lighting",
            "day_of_week",
            "types_of_junction",
            "hour",
        ]
        if c and c in df_eda.columns
    ]
    seen = set()
    cross_tabs: Dict[str, List[dict]] = {}
    for col in candidate_dims:
        if col in seen:
            continue
        seen.add(col)
        top_vals = df_eda[col].fillna("Missing").astype(str).value_counts().head(12).index.tolist()
        sub = df_eda[df_eda[col].fillna("Missing").astype(str).isin(top_vals)]
        ct = pd.crosstab(sub[col].fillna("Missing").astype(str), sub["severity_label"])
        rows = []
        for cat_val, row in ct.iterrows():
            rows.append({
                "category": str(cat_val),
                "Minor": int(row.get("Minor", 0)),
                "Serious": int(row.get("Serious", 0)),
                "Fatal": int(row.get("Fatal", 0)),
                "total": int(row.sum()),
            })
        cross_tabs[col] = sorted(rows, key=lambda r: r["total"], reverse=True)

    # Numeric correlation matrix (Pearson)
    num_cols = quality["numeric_features"][:10]
    corr_matrix = {}
    if len(num_cols) >= 2:
        corr_df = df_eda[num_cols].corr().fillna(0.0).round(3)
        corr_matrix = {
            "columns": list(corr_df.columns),
            "values": corr_df.values.tolist(),
        }

    return {
        "dataset_id": ds.id,
        "dataset_name": ds.name,
        "total_records": len(df_clean),
        "is_synthetic": dataset_source_kind(ds) == "synthetic",
        "severity_distribution": severity_dist,
        "missing_values": missing_chart,
        "cross_tabulations": cross_tabs,
        "correlation_matrix": corr_matrix,
        "disclaimer": "Exploratory statistics reflect observed associations in the dataset and do not imply causation.",
    }


def compute_dataset_hotspots(db: Session, dataset_id: str) -> dict:
    """Aggregates real geographic or road-area severity hotspots without inventing coordinates."""
    ds = get_dataset_or_404(db, dataset_id)
    df = load_dataset_dataframe(ds)
    version = db.query(DatasetVersion).filter_by(dataset_id=ds.id).order_by(DatasetVersion.version.desc()).first()
    mapping = version.preprocessing_config.get("mapping") if version else None
    if mapping:
        df = CsvMapping.model_validate(mapping).apply(df)
        df["accident_severity"] = df.pop("__target__").map(REVERSE_LABEL_MAPPING)
    df_clean, _ = clean_and_validate_dataframe(df, target_column=ds.target_column)
    df_clean["severity_label"] = df_clean["__target__"].map(REVERSE_LABEL_MAPPING)

    city_hotspots: List[dict] = []
    corridors: List[dict] = []

    if "city" in df_clean.columns:
        has_coords = "latitude" in df_clean.columns and "longitude" in df_clean.columns
        for city, grp in df_clean.groupby("city"):
            total = int(len(grp))
            fatal = int((grp["__target__"] == 2).sum())
            serious = int((grp["__target__"] == 1).sum())
            minor = int((grp["__target__"] == 0).sum())
            entry = {
                "location": str(city),
                "total_accidents": total,
                "fatal_count": fatal,
                "serious_count": serious,
                "minor_count": minor,
                "fatal_rate_pct": round(fatal / max(total, 1) * 100.0, 2),
                "latitude": round(float(grp["latitude"].mean()), 4) if has_coords else None,
                "longitude": round(float(grp["longitude"].mean()), 4) if has_coords else None,
            }
            city_hotspots.append(entry)
        if "road_type" in df_clean.columns:
            for (city, rtype), grp in df_clean.groupby(["city", "road_type"]):
                total = int(len(grp))
                fatal = int((grp["__target__"] == 2).sum())
                corridors.append({
                    "corridor": f"{city} — {rtype}",
                    "total_accidents": total,
                    "fatal_count": fatal,
                    "fatal_rate_pct": round(fatal / max(total, 1) * 100.0, 2),
                })
    elif "area_accident_occured" in df_clean.columns:
        for area, grp in df_clean.groupby("area_accident_occured"):
            total = int(len(grp))
            fatal = int((grp["__target__"] == 2).sum())
            serious = int((grp["__target__"] == 1).sum())
            minor = int((grp["__target__"] == 0).sum())
            city_hotspots.append({
                "location": str(area).strip(),
                "total_accidents": total,
                "fatal_count": fatal,
                "serious_count": serious,
                "minor_count": minor,
                "fatal_rate_pct": round(fatal / max(total, 1) * 100.0, 2),
                "latitude": None,
                "longitude": None,
            })
        if "road_allignment" in df_clean.columns:
            for (area, align), grp in df_clean.groupby(["area_accident_occured", "road_allignment"]):
                total = int(len(grp))
                if total < 10:
                    continue
                fatal = int((grp["__target__"] == 2).sum())
                corridors.append({
                    "corridor": f"{str(area).strip()} — {str(align).strip()}",
                    "total_accidents": total,
                    "fatal_count": fatal,
                    "fatal_rate_pct": round(fatal / max(total, 1) * 100.0, 2),
                })

    city_hotspots.sort(key=lambda x: (x["fatal_rate_pct"], x["total_accidents"]), reverse=True)
    corridors.sort(key=lambda x: (x["fatal_rate_pct"], x["total_accidents"]), reverse=True)

    return {
        "dataset_id": ds.id,
        "dataset_name": ds.name,
        "is_synthetic": dataset_source_kind(ds) == "synthetic",
        "has_coordinates": any(h["latitude"] is not None for h in city_hotspots),
        "location_hotspots": city_hotspots[:20],
        "high_risk_corridors": corridors[:20],
        "disclaimer": (
            "Synthetic dataset warning: geographic values are uniform/simulated."
            if dataset_source_kind(ds) == "synthetic"
            else "Aggregated strictly from observed dataset location/area columns; no coordinates are fabricated."
        ),
    }
