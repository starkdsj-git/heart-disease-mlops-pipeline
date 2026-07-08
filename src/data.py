from __future__ import annotations

from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
TARGET_COLUMN = "target"
COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def load_heart_data(path: str | Path) -> pd.DataFrame:
    """Load the processed Cleveland UCI heart disease data."""
    data_path = Path(path)
    df = pd.read_csv(data_path, header=None, names=COLUMNS, na_values="?")
    return clean_heart_data(df)


def clean_heart_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean data and convert the multiclass diagnosis to binary risk."""
    cleaned = df.copy()
    for column in COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna().reset_index(drop=True)
    cleaned[TARGET_COLUMN] = (cleaned[TARGET_COLUMN] > 0).astype(int)
    return cleaned


def split_features_target(df: pd.DataFrame):
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]
