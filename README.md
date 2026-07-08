# Heart Disease Risk MLOps Assignment

This repository is a complete student-style implementation for Assignment 01: an end-to-end MLOps workflow for the UCI Heart Disease dataset.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run The Pipeline

```bash
python scripts/eda.py
python scripts/train.py
pytest
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## Sample Prediction

```bash
curl -X POST http://localhost:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"age\":63,\"sex\":1,\"cp\":1,\"trestbps\":145,\"chol\":233,\"fbs\":1,\"restecg\":2,\"thalach\":150,\"exang\":0,\"oldpeak\":2.3,\"slope\":3,\"ca\":0,\"thal\":6}"
```

## Repository Contents

- `data/`: UCI Heart Disease dataset files.
- `src/`: data processing, model pipeline, and API code.
- `scripts/`: EDA and training scripts.
- `tests/`: unit tests for data and model code.
- `artifacts/`: generated EDA plots, metrics, sample requests, and training plots.
- `models/`: serialized production pipeline.
- `deployment/k8s/`: local Kubernetes manifests.
- `monitoring/`: Prometheus scrape configuration.
- `reports/`: final written report.
