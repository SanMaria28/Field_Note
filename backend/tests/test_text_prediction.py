import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend import api as api_module
from backend.text_prediction import TextPredictionRuntime, extract_text_features


def test_extract_text_features_counts_words_using_the_documented_tokenizer() -> None:
    assert extract_text_features("A child’s red kite, and mother's umbrella.") == {"CTP_Word Num": 7}


def test_extract_text_features_rejects_text_without_words() -> None:
    with pytest.raises(ValueError, match="Description must contain at least one word"):
        extract_text_features("... — !!!")


def test_research_prediction_endpoint_uses_typed_text_and_returns_no_confidence(
    tmp_path, monkeypatch
) -> None:
    training_features = pd.DataFrame({"CTP_Word Num": [2, 3, 10, 12]})
    training_labels = [0, 0, 1, 1]
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(solver="liblinear", random_state=42)),
        ]
    )
    pipeline.fit(training_features, training_labels)
    runtime = TextPredictionRuntime(pipeline, {}, "test-fingerprint")
    monkeypatch.setattr(api_module, "get_text_runtime", lambda: runtime)
    monkeypatch.setenv("COG_SCREEN_DB", str(tmp_path / "test.sqlite3"))

    description = "The child sees cookies in the jar."
    expected_prediction = runtime.predict(description)
    with TestClient(api_module.app) as client:
        response = client.post(
            "/api/research/text-prediction",
            json={"description": description},
        )

    assert response.status_code == 200
    result = response.json()
    assert result == expected_prediction
    assert result["features"] == {"CTP_Word Num": 7}
    assert result["predicted_label"] in {0, 1}
    assert "confidence" not in result
