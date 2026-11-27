import json
import sqlite3

from fastapi.testclient import TestClient

import backend.dataset_models as dataset_models
from backend.api import app
from backend.dataset_models import train_and_save_models
from backend.db import connect
from backend.tests.test_dataset_models import _make_synthetic_split


def intake_payload(patient_id: str = "CASE-TEST") -> dict:
    return {
        "patient_id": patient_id,
        "age": 70,
        "sex": "Prefer not to say",
        "language": "English",
        "clinician": "Test clinician",
        "notes": "",
    }


def test_health_and_description_session_lifecycle(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COG_SCREEN_DB", str(tmp_path / "test.sqlite3"))
    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}

        created = client.post("/api/sessions", json=intake_payload())
        assert created.status_code == 201
        session_id = created.json()["id"]
        assert created.json()["description"] == ""

        blank = client.put(
            f"/api/sessions/{session_id}/description",
            json={"description": "   "},
        )
        assert blank.status_code == 422

        saved = client.put(
            f"/api/sessions/{session_id}/description",
            json={"description": "A participant's picture description."},
        )
        assert saved.status_code == 200
        assert saved.json()["description"] == "A participant's picture description."
        assert "result" not in saved.json()
        assert "features" not in saved.json()
        assert "predicted_label" not in saved.json()

        sessions = client.get("/api/sessions?q=picture").json()
        assert len(sessions) == 1
        assert sessions[0]["id"] == session_id
        assert sessions[0]["description"] == "A participant's picture description."

        # Removed legacy routes return 404
        assert client.get("/api/research/text-metrics").status_code == 404
        assert client.post("/api/research/text-prediction", json={"description": "test"}).status_code == 404
        assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 404

        assert client.delete(f"/api/sessions/{session_id}").status_code == 200
        assert client.get(f"/api/sessions/{session_id}").status_code == 404


def test_legacy_synthetic_sessions_are_not_exposed(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COG_SCREEN_DB", str(tmp_path / "test.sqlite3"))
    with TestClient(app) as client:
        with connect() as connection:
            connection.execute(
                """INSERT INTO sessions
                (id, patient_id, age, sex, language, clinician, notes, created_at, synthetic, result)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
                (
                    "legacy-synthetic",
                    "SYNTH-OLD",
                    68,
                    "Prefer not to say",
                    "English",
                    "Demo clinician",
                    "Legacy synthetic row",
                    "2025-01-01T00:00:00+00:00",
                    '{"legacy":"obsolete"}',
                ),
            )

        assert client.get("/api/sessions").json() == []
        assert client.get("/api/sessions/legacy-synthetic").status_code == 404


def test_existing_session_database_migrates_without_exposing_legacy_outputs(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "existing.sqlite3"
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                age INTEGER NOT NULL,
                sex TEXT NOT NULL,
                language TEXT NOT NULL,
                clinician TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                synthetic INTEGER NOT NULL DEFAULT 0,
                audio_path TEXT,
                features TEXT,
                result TEXT,
                clinician_decision TEXT
            )"""
        )
        connection.execute(
            """INSERT INTO sessions
            (id, patient_id, age, sex, language, clinician, notes, created_at, result)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "existing-session",
                "CASE-OLD",
                70,
                "Prefer not to say",
                "English",
                "Existing clinician",
                "",
                "2025-01-01T00:00:00+00:00",
                '{"legacy":"obsolete"}',
            ),
        )
    connection.close()
    monkeypatch.setenv("COG_SCREEN_DB", str(db_path))

    with TestClient(app) as client:
        existing = client.get("/api/sessions/existing-session")
        assert existing.status_code == 200
        assert existing.json()["description"] == ""
        assert "result" not in existing.json()
        assert "features" not in existing.json()
        assert client.get("/api/sessions").json()[0]["patient_id"] == "CASE-OLD"


def test_dataset_endpoints_return_dual_models_and_per_case_shap(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COG_SCREEN_DB", str(tmp_path / "test.sqlite3"))
    train_csv = tmp_path / "Tencent_train_asr.csv"
    test_csv = tmp_path / "Tencent_test_asr.csv"
    artifacts_dir = tmp_path / "artifacts"
    model_path = artifacts_dir / "dataset_models.joblib"
    metrics_path = artifacts_dir / "metrics.json"

    _make_synthetic_split(30, seed=42, with_mmse=True).to_csv(train_csv, index=False)
    _make_synthetic_split(10, seed=99, with_mmse=False).to_csv(test_csv, index=False)

    monkeypatch.setattr(dataset_models, "_runtime", None)
    monkeypatch.setattr(dataset_models, "TRAIN_CSV", train_csv)
    monkeypatch.setattr(dataset_models, "TEST_CSV", test_csv)
    monkeypatch.setattr(dataset_models, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(dataset_models, "MODEL_ARTIFACT", model_path)
    monkeypatch.setattr(dataset_models, "METRICS_FILE", metrics_path)
    monkeypatch.setattr(
        dataset_models,
        "load_config",
        lambda: json.loads('{"dataset_model": {"include_age_sex_features": false}}'),
    )

    train_and_save_models(epochs=5)

    with TestClient(app) as client:
        subjects_resp = client.get("/api/dataset/subjects")
        assert subjects_resp.status_code == 200
        subjects = subjects_resp.json()
        assert len(subjects) == 10
        assert all(subject["mmse_ground_truth_available"] is False for subject in subjects)

        selected = subjects[0]
        detail_resp = client.get(f"/api/dataset/subjects/{selected['dataset_id']}?include_shap=true")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["predicted_mmse"] == selected["predicted_mmse"]
        assert detail["mmse_ground_truth_available"] is False
        assert set(detail["models"].keys()) == {"random_forest", "xgboost", "residual_mlp"}
        assert set(detail["shap"].keys()) == {"xgboost_ad", "mlp_ad", "mlp_mmse"}
        assert len(detail["shap"]["xgboost_ad"]["contributions"]) > 0
        assert len(detail["shap"]["mlp_ad"]["contributions"]) > 0
        assert len(detail["shap"]["mlp_mmse"]["contributions"]) > 0

        metrics = client.get("/api/dataset/metrics").json()
        assert "oof_validation" in metrics
        assert "test_evaluation" in metrics
        assert "roc_curves" in metrics
        assert "global_shap" in metrics
        assert "oof_rmse" in metrics["mmse"]
