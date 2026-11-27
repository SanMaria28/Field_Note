import json

import numpy as np
import pandas as pd
import pytest

import backend.dataset_models as dataset_models
from backend.dataset_models import DatasetError, VIFSelector, _feature_columns


def test_feature_columns_exclude_identifiers_targets_and_sensitive_fields_by_default() -> None:
    frame = pd.DataFrame([{
        "id": 1,
        "mmse": 22,
        "ad": 0,
        "age": 65,
        "sex": 1,
        "CTP_MFCC": 0.1,
        "CTP_TF-IDF": 0.2,
        "CTP_pause": 0.3,
    }])
    assert _feature_columns(frame, include_age_sex=False) == ["CTP_pause"]
    assert _feature_columns(frame, include_age_sex=True) == ["age", "sex", "CTP_pause"]


def test_vif_selector_removes_constant_and_duplicate_columns() -> None:
    independent = np.random.default_rng(42).normal(size=20)
    values = np.column_stack(
        [
            np.arange(20, dtype=float),
            np.arange(20, dtype=float),
            np.ones(20, dtype=float),
            independent,
        ]
    )
    selector = VIFSelector(threshold=10.0).fit(values)
    transformed = selector.transform(values)
    assert transformed.shape[1] == 2
    assert selector.get_support().sum() == 2


def test_stale_artifacts_fail_without_training_or_overwriting(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "dataset_models.joblib"
    metrics_path = tmp_path / "metrics.json"
    model_bytes = b"existing model artifact"
    metrics_bytes = json.dumps({"fingerprint": "stale", "evaluation": {}}).encode()
    model_path.write_bytes(model_bytes)
    metrics_path.write_bytes(metrics_bytes)

    monkeypatch.setattr(dataset_models, "_runtime", None)
    monkeypatch.setattr(dataset_models, "MODEL_ARTIFACT", model_path)
    monkeypatch.setattr(dataset_models, "METRICS_FILE", metrics_path)
    monkeypatch.setattr(dataset_models, "_file_fingerprint", lambda include_age_sex: "current")
    monkeypatch.setattr(
        dataset_models.joblib,
        "load",
        lambda _: {"fingerprint": "stale", "classifier": object(), "mmse_regressor": object()},
    )
    monkeypatch.setattr(
        dataset_models,
        "_train_runtime",
        lambda *args: pytest.fail("A stale artifact must not trigger training"),
    )

    with pytest.raises(DatasetError, match="Automatic training is disabled"):
        dataset_models.get_dataset_runtime()

    assert model_path.read_bytes() == model_bytes
    assert metrics_path.read_bytes() == metrics_bytes
