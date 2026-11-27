import json

import numpy as np
import pandas as pd
import pytest

import backend.dataset_models as dataset_models
from backend.dataset_models import (
    ClinicalPreprocessor,
    DatasetError,
    build_feature_matrix,
    extract_array_stats,
    train_and_save_models,
)


def test_extract_array_stats_and_build_feature_matrix() -> None:
    frame = pd.DataFrame(
        [
            {
                "id": "S1",
                "mmse": 26.0,
                "ad": 0,
                "age": 70,
                "sex": 1,
                "CTP_MFCC": "[1.0, 2.0, 3.0]",
                "CTP_TF-IDF": "[0.5 1.5]",
                "CTP_pause": 0.4,
            },
            {
                "id": "S2",
                "mmse": 18.0,
                "ad": 1,
                "age": 74,
                "sex": 0,
                "CTP_MFCC": np.nan,
                "CTP_TF-IDF": "[-1.0, 1.0]",
                "CTP_pause": 1.2,
            },
        ]
    )
    stats = extract_array_stats(frame["CTP_MFCC"], "CTP_MFCC")
    assert stats.loc[0, "CTP_MFCC_mean"] == pytest.approx(2.0)
    assert stats.loc[0, "CTP_MFCC_max"] == pytest.approx(3.0)
    assert np.isnan(stats.loc[1, "CTP_MFCC_mean"])

    matrix = build_feature_matrix(frame, include_age_sex=False)
    assert list(matrix.columns) == [
        "CTP_pause",
        "CTP_MFCC_mean",
        "CTP_MFCC_std",
        "CTP_MFCC_max",
        "CTP_TFIDF_mean",
        "CTP_TFIDF_std",
        "CTP_TFIDF_max",
    ]


def test_clinical_preprocessor_filters_constant_and_correlated_features() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(size=30)
    X_df = pd.DataFrame(
        {
            "const_col": np.ones(30),
            "f_base": base,
            "f_dup": base * 2.0 + 1.0,
            "f_indep_1": rng.normal(size=30),
            "f_indep_2": rng.normal(size=30),
        }
    )
    y = (base > 0).astype(float)

    prep = ClinicalPreprocessor(corr_threshold=0.85, n_features=3)
    X_sel = prep.fit_transform(X_df, y)
    assert X_sel.shape == (30, 3)
    assert "const_col" not in prep.kept_after_corr
    assert "f_dup" not in prep.kept_after_corr
    assert len(prep.selected_feature_names) == 3

    X_test_sel = prep.transform(X_df.iloc[:5])
    assert X_test_sel.shape == (5, 3)


def _make_synthetic_split(n_rows: int, seed: int, with_mmse: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.array([0, 1] * (n_rows // 2) + ([0] if n_rows % 2 else []))
    signal = np.where(labels == 1, 1.2, -1.2) + rng.normal(0, 0.4, size=n_rows)
    rows = []
    for idx in range(n_rows):
        mmse_val = np.nan
        if with_mmse and idx != 0:
            mmse_val = float(np.clip(26.0 - 8.0 * labels[idx] + rng.normal(0, 1.0), 0.0, 30.0))
        rows.append(
            {
                "id": f"{'TR' if with_mmse else 'TE'}_{idx:03d}",
                "ad": int(labels[idx]),
                "mmse": mmse_val,
                "age": int(65 + (idx % 15)),
                "sex": int(idx % 2),
                "CTP_MFCC": f"[{signal[idx]:.4f}, {signal[idx] * 0.5:.4f}, {signal[idx] + 1.0:.4f}]",
                "CTP_TF-IDF": f"[{0.1 + 0.3 * labels[idx]:.4f}, {0.2 + 0.1 * rng.normal():.4f}]",
                "feat_signal_a": float(signal[idx]),
                "feat_signal_b": float(signal[idx] * -0.8 + rng.normal(0, 0.2)),
                "feat_noise_1": float(rng.normal()),
                "feat_noise_2": float(rng.normal()),
                "feat_noise_3": float(rng.normal()),
                "feat_missing_drop": np.nan,
            }
        )
    return pd.DataFrame(rows)


def test_dual_modeling_pipeline_training_and_per_case_shap(tmp_path, monkeypatch) -> None:
    train_csv = tmp_path / "Tencent_train_asr.csv"
    test_csv = tmp_path / "Tencent_test_asr.csv"
    artifacts_dir = tmp_path / "artifacts"
    model_path = artifacts_dir / "dataset_models.joblib"
    metrics_path = artifacts_dir / "metrics.json"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"dataset_model": {"include_age_sex_features": False}}), encoding="utf-8")

    _make_synthetic_split(30, seed=42, with_mmse=True).to_csv(train_csv, index=False)
    _make_synthetic_split(10, seed=99, with_mmse=False).to_csv(test_csv, index=False)

    monkeypatch.setattr(dataset_models, "_runtime", None)
    monkeypatch.setattr(dataset_models, "TRAIN_CSV", train_csv)
    monkeypatch.setattr(dataset_models, "TEST_CSV", test_csv)
    monkeypatch.setattr(dataset_models, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(dataset_models, "MODEL_ARTIFACT", model_path)
    monkeypatch.setattr(dataset_models, "METRICS_FILE", metrics_path)
    monkeypatch.setattr(dataset_models, "load_config", lambda: json.loads(config_path.read_text(encoding="utf-8")))

    evaluation = train_and_save_models(epochs=6)
    assert model_path.is_file()
    assert metrics_path.is_file()
    assert evaluation["train_rows"] == 30
    assert evaluation["test_rows"] == 10
    assert evaluation["mmse"]["train_rows_with_ground_truth"] == 29
    assert set(evaluation["oof_validation"].keys()) == {"random_forest", "xgboost", "residual_mlp"}
    assert set(evaluation["test_evaluation"].keys()) == {"random_forest", "xgboost", "residual_mlp"}
    assert len(evaluation["global_shap"]["top_features"]) > 0

    monkeypatch.setattr(dataset_models, "_runtime", None)
    runtime = dataset_models.get_dataset_runtime()
    subjects = runtime.test_subjects()
    assert len(subjects) == 10

    case = runtime.test_subject(subjects[0]["dataset_id"], include_shap=True)
    assert case["mmse_ground_truth_available"] is False
    assert 0.0 <= case["predicted_mmse"] <= 30.0
    assert set(case["models"].keys()) == {"random_forest", "xgboost", "residual_mlp"}
    assert set(case["shap"].keys()) == {"xgboost_ad", "mlp_ad", "mlp_mmse"}

    for key in ("xgboost_ad", "mlp_ad", "mlp_mmse"):
        shap_block = case["shap"][key]
        total_shap = sum(item["shap_value"] for item in shap_block["contributions"])
        assert shap_block["base_value"] + total_shap == pytest.approx(shap_block["output_value"], abs=1e-4)


def test_stale_artifacts_fail_without_overwriting(tmp_path, monkeypatch) -> None:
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
        lambda _: {"fingerprint": "stale", "kept_columns": [], "folds": []},
    )

    with pytest.raises(DatasetError, match="do not match the current dataset"):
        dataset_models.get_dataset_runtime()

    assert model_path.read_bytes() == model_bytes
    assert metrics_path.read_bytes() == metrics_bytes
