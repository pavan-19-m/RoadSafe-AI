"""Explicit, immutable mapping from uploaded CSV features to a model schema."""

import re

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .preprocessing import LEAKAGE_COLUMNS, REVERSE_LABEL_MAPPING

INJURY_LABELS = {
    "minor": 0, "slight injury": 0, "serious": 1, "serious injury": 1,
    "fatal": 2, "fatal injury": 2,
}


class CsvMapping(BaseModel):
    aliases: dict[str, str] = Field(default_factory=dict)  # source column -> model feature
    categories: dict[str, dict[str, str]] = Field(default_factory=dict)
    scales: dict[str, float] = Field(default_factory=dict)
    target: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    confirmed_injury_semantics: bool = False

    def apply(self, frame):
        normalize = lambda name: str(name).strip().lower()
        frame = frame.rename(columns=normalize).copy()
        aliases = {normalize(source): normalize(dest) for source, dest in self.aliases.items()}
        if not set(aliases) <= set(frame.columns):
            raise ValueError("An aliased source column is missing")
        target = normalize(self.target) if self.target else None
        if target in aliases:
            raise ValueError("The target cannot be aliased into a feature")
        for source, dest in aliases.items():
            if is_leakage(source) or is_leakage(dest):
                raise ValueError(f"Potential target leakage in alias {source} -> {dest}")
        frame = frame.rename(columns=aliases)
        if frame.columns.duplicated().any() or "__target__" in frame.columns:
            raise ValueError("CSV column names must be unique after normalization and mapping")
        for name, mapping in self.categories.items():
            if name not in frame or name == target:
                raise ValueError(f"Invalid category mapping column: {name}")
            frame[name] = frame[name].map(lambda value: mapping.get(str(value), value) if pd.notna(value) else value)
        for name, scale in self.scales.items():
            if name not in frame or name == target or not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid unit multiplier for {name}")
            original = frame[name]
            converted = pd.to_numeric(original, errors="coerce") * scale
            frame[name] = converted.where(converted.notna(), original)
        if target is not None:
            if target not in frame or not self.confirmed_injury_semantics:
                raise ValueError("Confirm compatible injury definitions and select an existing target column")
            label_map = {normalize(key): normalize(value) for key, value in self.labels.items()}
            if not set(label_map.values()) <= set(INJURY_LABELS):
                raise ValueError("Mapped labels must represent Minor, Serious or Fatal injury")
            labels = frame.pop(target).map(lambda value: normalize(value))
            frame["__target__"] = labels.map(lambda value: INJURY_LABELS.get(label_map.get(value, value)))
        return frame


def is_leakage(name):
    return name in LEAKAGE_COLUMNS or bool(re.search(r"(^|_)(id|injur\w*|casualt\w*|fatal\w*|death\w*|severity|target)(_|$)", name))


def combine_sources(frames, features):
    if not features or len(set(features)) != len(features) or any(is_leakage(name) for name in features):
        raise ValueError("Select unique non-leakage predictors")
    selected = []
    for frame in frames:
        if not set(features) <= set(frame.columns) or "__target__" not in frame:
            raise ValueError("Every training source must map to every selected predictor and an injury target")
        if frame["__target__"].isna().any():
            raise ValueError("Training data contains unmapped or missing target labels")
        selected.append(frame[[*features, "__target__"]])
    combined = pd.concat(selected, ignore_index=True)
    return combined.drop_duplicates().reset_index(drop=True)
