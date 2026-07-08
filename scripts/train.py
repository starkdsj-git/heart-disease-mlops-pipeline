from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data import FEATURE_COLUMNS, load_heart_data, split_features_target
from src.modeling import build_models, cross_validate_model, evaluate_holdout


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    artifacts_dir = Path("artifacts/training")
    models_dir = Path("models")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_heart_data("data/processed.cleveland.data")
    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    results = {}
    fitted_models = {}
    for name, model in build_models().items():
        cv_metrics = cross_validate_model(model, x_train, y_train)
        model.fit(x_train, y_train)
        holdout_metrics = evaluate_holdout(model, x_test, y_test)
        results[name] = {"cv": cv_metrics, "holdout": holdout_metrics}
        fitted_models[name] = model

    best_name = max(results, key=lambda item: results[item]["holdout"]["roc_auc"])
    best_model = fitted_models[best_name]
    model_bundle = {
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "pipeline": best_model,
        "metrics": results[best_name],
    }
    with (models_dir / "heart_disease_pipeline.pkl").open("wb") as file:
        pickle.dump(model_bundle, file)

    metrics_payload = {"best_model": best_name, "models": results}
    save_json(artifacts_dir / "metrics.json", metrics_payload)
    pd.DataFrame(
        [
            {"model": model_name, "split": split, **metrics}
            for model_name, split_payload in results.items()
            for split, metrics in split_payload.items()
        ]
    ).to_csv(artifacts_dir / "metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(best_model, x_test, y_test, ax=ax)
    ax.set_title(f"Holdout confusion matrix: {best_name}")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(best_model, x_test, y_test, ax=ax)
    ax.set_title(f"Holdout ROC curve: {best_name}")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "roc_curve.png", dpi=180)
    plt.close(fig)

    try:
        import mlflow

        mlflow.set_tracking_uri("file:mlruns")
        mlflow.set_experiment("heart-disease-risk")
        for name, model in fitted_models.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_params(model.get_params())
                for split, metrics in results[name].items():
                    for metric, value in metrics.items():
                        mlflow.log_metric(f"{split}_{metric}", value)
                mlflow.sklearn.log_model(model, artifact_path="model")
                mlflow.log_artifacts(str(artifacts_dir))
    except Exception as exc:
        save_json(artifacts_dir / "mlflow_fallback_log.json", {"reason": str(exc), "results": results})

    sample = x_test.head(3).copy()
    sample.to_json(artifacts_dir / "sample_requests.json", orient="records", indent=2)


if __name__ == "__main__":
    main()
