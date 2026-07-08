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


def image(path: str, width: float = 6.0 * inch):
    p = Path(path)
    if not p.exists():
        return Paragraph(f"Missing generated artifact: {path}", getSampleStyleSheet()["BodyText"])
    return Image(str(p), width=width, height=width * 0.62)


def caption(text: str, style):
    return Paragraph(f"<i>{text}</i>", style)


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
    table = Table(
        rows,
        repeatRows=1,
        colWidths=[1.55 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch, 0.85 * inch, 0.85 * inch],
    )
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


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#506168"))
    canvas.drawRightString(A4[0] - 0.65 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_story():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=1, fontSize=20, leading=24))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#1f4e5f")))
    styles.add(ParagraphStyle(name="StudentBody", parent=styles["BodyText"], fontSize=10.35, leading=14.2, spaceAfter=8))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9, leading=12, textColor=colors.HexColor("#3f4d52")))

    metrics = json.loads(Path("artifacts/training/metrics.json").read_text(encoding="utf-8"))
    best_key = metrics["best_model"]
    best_name = best_key.replace("_", " ").title()
    best_metrics = metrics["models"][best_key]["holdout"]

    story = [
        para("Heart Disease Risk Prediction: MLOps Assignment 01", styles["TitleCenter"]),
        Spacer(1, 0.18 * inch),
        para("Student Submission Report", styles["Heading2"]),
        para("Course: Machine Learning Operations (AIMLCZG523)", styles["BodyText"]),
        para("Dataset: UCI Heart Disease - processed Cleveland subset", styles["BodyText"]),
        para("GitHub Repository: https://github.com/starkdsj-git/heart-disease-mlops-pipeline", styles["BodyText"]),
        Spacer(1, 0.28 * inch),
        para("Project Overview", styles["Section"]),
        para(
            "The aim of this assignment is to show an end-to-end MLOps workflow, not only to train a machine learning model. "
            "I selected the UCI Heart Disease dataset supplied with the assignment and built a binary classifier that predicts whether a patient is likely to have heart disease risk.",
            styles["StudentBody"],
        ),
        para(
            "The project includes data cleaning, exploratory data analysis, feature engineering, model comparison, experiment artifacts, unit testing, API serving, Docker packaging, deployment configuration, and basic monitoring. "
            "I have written this report as a record of what I did and why I made each choice. The implementation is simple enough to explain during a demo, but it still follows the production-style steps expected in the assignment.",
            styles["StudentBody"],
        ),
        metrics_table(metrics),
        Spacer(1, 0.12 * inch),
        para(
            f"The final selected model is <b>{best_name}</b>. It achieved holdout accuracy {best_metrics['accuracy']:.3f}, precision {best_metrics['precision']:.3f}, recall {best_metrics['recall']:.3f}, and ROC-AUC {best_metrics['roc_auc']:.3f}.",
            styles["StudentBody"],
        ),
        PageBreak(),
        para("1. Data Acquisition And Cleaning", styles["Section"]),
        para(
            "The dataset was taken from the Heart Disease files provided in the assignment ZIP. The original archive contains multiple hospital sources, but I used processed.cleveland.data because the dataset documentation says that the Cleveland subset is the common file used in previous machine learning experiments.",
            styles["StudentBody"],
        ),
        para(
            "The file does not have a header row, so I assigned the standard 14 column names: age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, oldpeak, slope, ca, thal, and target. The original target value ranges from 0 to 4. For this assignment, I converted it into a binary target where 0 means no heart disease and 1 means heart disease presence or risk.",
            styles["StudentBody"],
        ),
        para(
            "Missing values were represented by '?' in the raw file. I converted those symbols into null values and removed incomplete records. This is acceptable here because the processed Cleveland dataset is small but still has enough records after cleaning for a classroom MLOps assignment. The cleaned output is saved as data/cleaned_heart.csv so the training result can be reproduced.",
            styles["StudentBody"],
        ),
        Spacer(1, 0.1 * inch),
        image("artifacts/eda/class_balance.png", width=5.25 * inch),
        caption("Figure 1: Class balance after converting the target into binary labels.", styles["Small"]),
        PageBreak(),
        para("2. Exploratory Data Analysis", styles["Section"]),
        para(
            "In the EDA step, I focused on understanding the patient measurements before training the model. I generated summary statistics, class balance, histograms, and a correlation heatmap. This helped me check whether the data looked reasonable and whether there were obvious relationships between the features and the target.",
            styles["StudentBody"],
        ),
        para(
            "The histograms show that age and maximum heart rate have visible differences between the two classes. Patients with disease risk are generally more concentrated in older age ranges, while higher maximum heart rate is more common in the no-disease group. Cholesterol and resting blood pressure have overlap between classes, so they may help only when combined with other features.",
            styles["StudentBody"],
        ),
        image("artifacts/eda/feature_histograms.png", width=6.0 * inch),
        caption("Figure 2: Selected feature distributions grouped by the binary target.", styles["Small"]),
        PageBreak(),
        para("3. Correlation Review", styles["Section"]),
        para(
            "The correlation heatmap was useful because it showed that heart disease prediction cannot be solved by one feature alone. Some variables have stronger relationships with the target, such as chest pain type, exercise-induced angina, oldpeak, ca, thal, and maximum heart rate. However, none of them is perfect on its own.",
            styles["StudentBody"],
        ),
        para(
            "This observation influenced my model choice. A linear model such as Logistic Regression is good as a baseline because it is explainable and stable. A Random Forest can capture more non-linear combinations of medical features. Comparing both models makes the experiment more balanced than depending on only one algorithm.",
            styles["StudentBody"],
        ),
        image("artifacts/eda/correlation_heatmap.png", width=5.65 * inch),
        caption("Figure 3: Correlation heatmap of cleaned numeric features.", styles["Small"]),
        PageBreak(),
        para("4. Feature Engineering And Preprocessing Pipeline", styles["Section"]),
        para(
            "For feature engineering, I separated the variables into numeric measurements and categorical-style medical codes. Numeric columns such as age, resting blood pressure, cholesterol, maximum heart rate, and oldpeak were standardized. The coded columns such as sex, chest pain type, fasting blood sugar, ECG result, slope, ca, and thal were one-hot encoded.",
            styles["StudentBody"],
        ),
        para(
            "I used a scikit-learn ColumnTransformer and Pipeline so that preprocessing and model training stay together. This is important in MLOps because the same transformation must happen during training and production inference. If preprocessing is done separately in a notebook, it is easy to make mistakes later when the API receives live input.",
            styles["StudentBody"],
        ),
        para(
            "The final saved object is not just a model; it is a full pipeline bundle. It stores the feature list, fitted preprocessing steps, chosen classifier, and metrics. This makes the project more reproducible and safer to serve through the API.",
            styles["StudentBody"],
        ),
        para("Numeric features: age, trestbps, chol, thalach, oldpeak.", styles["StudentBody"]),
        para("Encoded features: sex, cp, fbs, restecg, exang, slope, ca, thal.", styles["StudentBody"]),
        PageBreak(),
        para("5. Model Development And Experiment Results", styles["Section"]),
        para(
            "I trained two classification models: Logistic Regression and Random Forest. Logistic Regression was used as the baseline because it is simple, fast, and easier to explain. Random Forest was used as the second model because it can learn feature interactions and is often strong on tabular datasets.",
            styles["StudentBody"],
        ),
        para(
            "The dataset was split into training and holdout sets using stratification so that both classes were represented properly. I used five-fold cross-validation on the training data and then evaluated the fitted models on a separate holdout set. The metrics used were accuracy, precision, recall, and ROC-AUC. ROC-AUC was especially important because this is a risk prediction task, where probability ranking matters.",
            styles["StudentBody"],
        ),
        metrics_table(metrics),
        Spacer(1, 0.1 * inch),
        image("artifacts/training/roc_curve.png", width=4.55 * inch),
        caption("Figure 4: ROC curve for the final selected model on the holdout split.", styles["Small"]),
        PageBreak(),
        para("6. Final Model Evaluation", styles["Section"]),
        para(
            f"Based on the holdout ROC-AUC, I selected {best_name} as the final production model. Logistic Regression and Random Forest had similar accuracy and recall on the holdout set, but Random Forest gave the slightly better ROC-AUC. This means it ranked positive and negative cases a little better in the final evaluation.",
            styles["StudentBody"],
        ),
        para(
            "The confusion matrix gives a practical view of the results at the default 0.50 threshold. In a medical setting, false negatives can be more serious because a risky patient may be missed. For a real hospital deployment, I would discuss the decision threshold with medical experts and possibly choose a lower threshold to improve recall. For this assignment, I kept the standard threshold and reported all metrics clearly.",
            styles["StudentBody"],
        ),
        image("artifacts/training/confusion_matrix.png", width=4.8 * inch),
        caption("Figure 5: Holdout confusion matrix for the selected model.", styles["Small"]),
        PageBreak(),
        para("7. Experiment Tracking And Reproducibility", styles["Section"]),
        para(
            "For experiment tracking, the training script is designed to log parameters, metrics, model artifacts, and plots. It attempts to use MLflow with a local file tracking URI. Since environments can differ, I also wrote fallback metric files to artifacts/training/metrics.json and artifacts/training/metrics.csv. This way the experiment results are still available even if MLflow is not installed on the evaluator's machine.",
            styles["StudentBody"],
        ),
        para(
            "Reproducibility is handled through requirements.txt, fixed random states, source-controlled scripts, saved metrics, and the serialized pipeline. A clean run can execute python scripts/eda.py, python scripts/train.py, and pytest. The model is saved as models/heart_disease_pipeline.pkl, and the sample API inputs are saved in artifacts/training/sample_requests.json.",
            styles["StudentBody"],
        ),
        para(
            "I also added unit tests for data loading and model fitting. These tests are small, but they protect the most important parts of the pipeline: the target must remain binary, missing values must be handled, and the model pipeline must be able to train and predict.",
            styles["StudentBody"],
        ),
        PageBreak(),
        para("8. API, CI/CD, Containerization, And Monitoring", styles["Section"]),
        para(
            "The model is served using FastAPI. The /predict endpoint accepts JSON input with all patient features and returns the predicted class, confidence score, and model name. The /health endpoint confirms whether the service is running, and /metrics exposes Prometheus-compatible metrics.",
            styles["StudentBody"],
        ),
        para(
            "For CI/CD, I added a GitHub Actions workflow. The workflow installs dependencies, runs pytest, executes the EDA script, runs training, and uploads generated artifacts. This means future changes to the code can be checked automatically. If the tests or training step fail, the pipeline will fail, which is a basic but important production-readiness practice.",
            styles["StudentBody"],
        ),
        para(
            "The Dockerfile packages the API code and saved model so it can be run in an isolated environment. The expected local command is docker build -t heart-disease-api:latest . followed by docker run -p 8000:8000 heart-disease-api:latest. If port 8000 is already busy, the API can be started on another port such as 8001.",
            styles["StudentBody"],
        ),
        para(
            "For deployment, I included a Kubernetes manifest with a two-replica Deployment and a LoadBalancer Service. For monitoring, the API exposes request count and latency metrics using prometheus-client, and the Prometheus configuration shows how to scrape the /metrics endpoint.",
            styles["StudentBody"],
        ),
        PageBreak(),
        para("9. Architecture, Limitations, And Conclusion", styles["Section"]),
        para(
            "Architecture: UCI dataset -> cleaning and EDA -> preprocessing pipeline -> model comparison -> serialized model -> FastAPI service -> Docker image -> CI/CD workflow -> Kubernetes deployment -> Prometheus metrics and request logs.",
            styles["StudentBody"],
        ),
        para(
            "The main limitation of this project is the dataset size. The Cleveland subset is useful for learning, but it is not enough for direct clinical use. The model should be validated on larger and newer patient data before any real medical decision-making. More work could also include threshold tuning, model explainability, drift monitoring, and a proper cloud deployment with a public endpoint.",
            styles["StudentBody"],
        ),
        para(
            "Overall, this assignment helped me understand that MLOps is about the complete lifecycle of a model. A model is useful only when the data process is repeatable, the code is tested, the artifact is packaged, the API can serve predictions, and monitoring exists after deployment. This project demonstrates those steps in a compact but complete way.",
            styles["StudentBody"],
        ),
        para(
            "For the short video demonstration, I will show the repository structure, run the EDA and training scripts, run pytest, start the FastAPI service, test /health and /predict, and then briefly show the Dockerfile, GitHub Actions workflow, Kubernetes YAML, and Prometheus configuration.",
            styles["StudentBody"],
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
    doc.build(build_story(), onFirstPage=add_page_number, onLaterPages=add_page_number)


if __name__ == "__main__":
    main()
