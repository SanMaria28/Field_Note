import sqlite3

from backend.db import connect
from backend.dataset_models import get_dataset_runtime
from fastapi.testclient import TestClient

from backend.api import app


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

        assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 404
        assert client.put(f"/api/sessions/{session_id}/audio", content=b"audio").status_code == 404
        assert client.post("/api/samples", json={"case": "standalone"}).status_code == 404
        assert client.get("/api/compare?first=a&second=b").status_code == 404
        assert client.get(f"/api/sessions/{session_id}/report").status_code == 404
        assert client.post(f"/api/sessions/{session_id}/review", json={"action": "accept"}).status_code == 404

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


def test_dataset_endpoints_use_saved_models_and_test_rows(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COG_SCREEN_DB", str(tmp_path / "test.sqlite3"))
    runtime = get_dataset_runtime()
    expected_subjects = runtime.test_subjects()
    assert len(expected_subjects) == 48

    with TestClient(app) as client:
        subjects = client.get("/api/dataset/subjects")
        assert subjects.status_code == 200
        assert len(subjects.json()) == 48
        assert all(subject["mmse_ground_truth_available"] is False for subject in subjects.json())

        selected = expected_subjects[0]
        preview = client.get(f"/api/dataset/subjects/{selected['dataset_id']}")
        assert preview.status_code == 200
        assert preview.json()["predicted_mmse"] == selected["predicted_mmse"]
        assert preview.json()["mmse_ground_truth_available"] is False

        metrics = client.get("/api/dataset/metrics").json()
        assert metrics["classification"]["test_evaluation"]
        assert "test_evaluation" not in metrics["mmse"]
