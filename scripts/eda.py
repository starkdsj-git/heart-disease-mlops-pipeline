from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data import TARGET_COLUMN, load_heart_data


def main() -> None:
    data_path = Path("data/processed.cleveland.data")
    output_dir = Path("artifacts/eda")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_heart_data(data_path)
    df.to_csv("data/cleaned_heart.csv", index=False)
    df.describe().round(3).to_csv(output_dir / "summary_statistics.csv")
    df[TARGET_COLUMN].value_counts().sort_index().to_csv(output_dir / "class_balance.csv")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, column in zip(axes.ravel(), ["age", "trestbps", "chol", "thalach"]):
        sns.histplot(data=df, x=column, hue=TARGET_COLUMN, kde=True, bins=20, ax=ax)
        ax.set_title(f"{column} distribution by target")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_histograms.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    class_counts = df[TARGET_COLUMN].map({0: "No disease", 1: "Disease risk"}).value_counts()
    sns.barplot(x=class_counts.index, y=class_counts.values, ax=ax)
    ax.set_title("Class balance")
    ax.set_ylabel("Records")
    fig.tight_layout()
    fig.savefig(output_dir / "class_balance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
