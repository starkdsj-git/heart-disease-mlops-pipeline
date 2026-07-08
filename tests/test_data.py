from pathlib import Path

from src.data import FEATURE_COLUMNS, TARGET_COLUMN, load_heart_data


def test_load_heart_data_returns_binary_target():
    df = load_heart_data(Path("data/processed.cleveland.data"))
    assert set(FEATURE_COLUMNS).issubset(df.columns)
    assert TARGET_COLUMN in df.columns
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})
    assert df.isna().sum().sum() == 0
