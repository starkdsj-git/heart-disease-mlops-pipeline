from pathlib import Path

from src.data import load_heart_data, split_features_target
from src.modeling import build_models


def test_model_pipeline_can_fit_and_predict():
    df = load_heart_data(Path("data/processed.cleveland.data")).head(80)
    x, y = split_features_target(df)
    model = build_models()["logistic_regression"]
    model.fit(x, y)
    predictions = model.predict(x.head(5))
    probabilities = model.predict_proba(x.head(5))
    assert len(predictions) == 5
    assert probabilities.shape == (5, 2)
