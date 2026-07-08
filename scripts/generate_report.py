from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


REPORT_PATH = Path("reports/Heart_Disease_MLOps_Assignment_Report.pdf")


def para(text: str, style):
    return Paragraph(text, style)


def image(path: str, width: float = 6.2 * inch):
    p = Path(path)
    if not p.exists():
        return Paragraph(f"Missing generated artifact: {path}", getSampleStyleSheet()["BodyText"])
    return Image(str(p), width=width, height=width * 0.62)


def metrics_table(metrics: dict):
    rows = [["Model", "Split", "Accuracy", "Precision", "Recall", "ROC-AUC"]]
    for model_name, split_payload in metrics["models"].items():
        for split, values in split_payload.items():
            rows.append(
                [
                    model_name.replace("_", " ").title(),
                    split.upper(),
                    f"{values['accuracy']:.3f}",
                    f"{values['precision']:.3f}",
                    f"{values['recall']:.3f}",
                    f"{values['roc_auc']:.3f}",
                ]
            )
    table = Table(rows, repeatRows=1, colWidths=[1.55 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch, 0.85 * inch, 0.85 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e5f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c8d1d6")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (2, 1), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef5f3")]),
            ]
        )
    )
    return table


def build_story():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=1, fontSize=20, leading=24))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#1f4e5f")))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9, leading=12))

    metrics = json.loads(Path("artifacts/training/metrics.json").read_text(encoding="utf-8"))
    best = metrics["best_model"].replace("_", " ").title()

    story = [
        para("Heart Disease Risk Prediction: MLOps Assignment 01", styles["TitleCenter"]),
        Spacer(1, 0.2 * inch),
        para("Student Submission Report", styles["Heading2"]),
        para("Course: Machine Learning Operations (AIMLCZG523)", styles["BodyText"]),
        para("Dataset: UCI Heart Disease - processed Cleveland subset", styles["BodyText"]),
        para("Repository: Local submission folder with code, tests, model artifacts, Docker, CI/CD, deployment manifests, and monitoring configuration.", styles["BodyText"]),
        Spacer(1, 0.35 * inch),
        para("Executive Summary", styles["Section"]),
        para(
            "This assignment implements an end-to-end machine learning operations workflow for predicting heart disease risk from patient health records. "
            "The solution uses a reproducible preprocessing pipeline, compares Logistic Regression and Random Forest classifiers, logs metrics and artifacts, "
            "packages the selected model, exposes it through a FastAPI service, and includes CI/CD, Docker, Kubernetes, and monitoring assets.",
            styles["BodyText"],
        ),
        Spacer(1, 0.2 * inch),
        metrics_table(metrics),
        Spacer(1, 0.15 * inch),
        para(f"The selected production model is <b>{best}</b>, chosen by holdout ROC-AUC.", styles["BodyText"]),
        PageBreak(),
        para("1. Data Acquisition And Cleaning", styles["Section"]),
        para(
            "The dataset was taken from the UCI Heart Disease archive supplied with the assignment. I used processed.cleveland.data because the dataset notes state that "
            "the Cleveland subset is the standard file used in published ML experiments. The original target has values 0 to 4; I converted it into a binary classification "
            "target where 0 means no disease and 1 means disease presence. Missing values marked as '?' were converted to nulls and removed before training.",
            styles["BodyText"],
        ),
        Spacer(1, 0.15 * inch),
        image("artifacts/eda/class_balance.png"),
        PageBreak(),
        para("2. Exploratory Data Analysis", styles["Section"]),
        para(
            "The EDA focused on clinical variables that are directly meaningful for risk prediction: age, resting blood pressure, cholesterol, and maximum heart rate. "
            "The class distribution is reasonably balanced, so the pipeline uses stratified splitting and class-aware model settings instead of heavy resampling.",
            styles["BodyText"],
        ),
        Spacer(1, 0.12 * inch),
        image("artifacts/eda/feature_histograms.png"),
        PageBreak(),
        para("3. Correlation Review", styles["Section"]),
        para(
            "The heatmap shows that no single feature dominates the target. This supports using multivariate classifiers that combine clinical signals instead of making "
            "a rule from one measurement. Features such as chest pain type, exercise-induced angina, maximum heart rate, oldpeak, ca, and thal are useful risk indicators.",
            styles["BodyText"],
        ),
        Spacer(1, 0.12 * inch),
        image("artifacts/eda/correlation_heatmap.png"),
        PageBreak(),
        para("4. Feature Engineering And Pipeline", styles["Section"]),
        para(
            "The production pipeline separates numeric and categorical-style medical attributes. Numeric fields are standardized, while discrete clinical codes are one-hot "
            "encoded with unknown-category handling. Keeping preprocessing inside the scikit-learn pipeline ensures that training and inference use the same transformations.",
            styles["BodyText"],
        ),
        para(
            "Numeric features: age, trestbps, chol, thalach, oldpeak. Encoded features: sex, cp, fbs, restecg, exang, slope, ca, thal. "
            "The final model artifact stores both the feature order and the fitted preprocessing pipeline.",
            styles["BodyText"],
        ),
        PageBreak(),
        para("5. Model Development", styles["Section"]),
        para(
            "Two models were trained: Logistic Regression as an interpretable baseline and Random Forest as a nonlinear model. Both models were evaluated using five-fold "
            "stratified cross-validation on the training split and a separate 20 percent holdout split. The metrics include accuracy, precision, recall, and ROC-AUC.",
            styles["BodyText"],
        ),
        Spacer(1, 0.15 * inch),
        metrics_table(metrics),
        Spacer(1, 0.15 * inch),
        image("artifacts/training/roc_curve.png"),
        PageBreak(),
        para("6. Final Model Evaluation", styles["Section"]),
        para(
            "The final model was selected by holdout ROC-AUC because the task is risk screening and probability ranking is important. Precision and recall are reported "
            "to understand the tradeoff between false alarms and missed high-risk patients. The confusion matrix below summarizes holdout behavior at a 0.50 threshold.",
            styles["BodyText"],
        ),
        Spacer(1, 0.15 * inch),
        image("artifacts/training/confusion_matrix.png"),
        PageBreak(),
        para("7. Experiment Tracking And Reproducibility", styles["Section"]),
        para(
            "The training script attempts to use MLflow with a local file tracking URI. If MLflow is not available on the execution machine, it writes the same run metrics "
            "to artifacts/training/metrics.json and artifacts/training/metrics.csv. The serialized model bundle is saved as models/heart_disease_pipeline.pkl.",
            styles["BodyText"],
        ),
        para(
            "The repository includes requirements.txt, source-controlled preprocessing code, tests, generated sample requests, and a cleaned CSV. A clean setup can run "
            "python scripts/eda.py, python scripts/train.py, and pytest to reproduce the artifacts.",
            styles["BodyText"],
        ),
        PageBreak(),
        para("8. API, CI/CD, And Containerization", styles["Section"]),
        para(
            "The model is served through FastAPI. The /predict endpoint accepts JSON patient features and returns the binary prediction, confidence score, and model name. "
            "The /health endpoint supports readiness checks, and /metrics exposes Prometheus metrics for request count and latency.",
            styles["BodyText"],
        ),
        para(
            "The GitHub Actions workflow installs dependencies, runs unit tests, executes EDA and training, and uploads generated artifacts. The Dockerfile packages the API "
            "with the trained model so it can run in an isolated container.",
            styles["BodyText"],
        ),
        PageBreak(),
        para("9. Deployment And Monitoring", styles["Section"]),
        para(
            "The deployment/k8s/deployment.yaml file defines a two-replica Kubernetes Deployment and a LoadBalancer Service for local Kubernetes or cloud deployment. "
            "The monitoring/prometheus.yml file scrapes the API /metrics endpoint. In a full cloud submission, screenshots should show the CI run, Docker build, "
            "Kubernetes pods/services, API prediction response, and Prometheus or Grafana dashboard.",
            styles["BodyText"],
        ),
        para(
            "Local access instructions: build the image with docker build -t heart-disease-api:latest ., run it with docker run -p 8000:8000 heart-disease-api:latest, "
            "then test http://localhost:8000/health and send a JSON request to http://localhost:8000/predict.",
            styles["BodyText"],
        ),
        PageBreak(),
        para("10. Architecture And Conclusion", styles["Section"]),
        para(
            "Architecture: UCI dataset -> cleaning and EDA -> preprocessing pipeline -> model comparison -> serialized model -> FastAPI service -> Docker image -> "
            "CI/CD workflow -> Kubernetes deployment -> Prometheus metrics and request logs.",
            styles["BodyText"],
        ),
        para(
            "This project demonstrates the main MLOps expectations of the assignment: reproducible data preparation, model comparison, experiment evidence, reusable model "
            "packaging, tests, automated workflow configuration, API serving, containerization, deployment manifests, and basic monitoring. The implementation is intentionally "
            "kept compact so each component can be understood and defended during evaluation.",
            styles["BodyText"],
        ),
    ]
    return story


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Heart Disease MLOps Assignment Report",
    )
    doc.build(build_story())


if __name__ == "__main__":
    main()
