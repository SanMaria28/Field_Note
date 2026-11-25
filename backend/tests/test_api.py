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


def test_health_and_session_lifecycle(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COG_SCREEN_DB", str(tmp_path / "test.sqlite3"))
    monkeypatch.setenv("COG_SCREEN_AUDIO", str(tmp_path / "audio"))
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"

        created = client.post("/api/sessions", json=intake_payload())
        assert created.status_code == 201
        session_id = created.json()["id"]
        assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 409

        uploaded = client.put(
            f"/api/sessions/{session_id}/audio",
            content=b"test audio bytes",
            headers={"content-type": "audio/webm"},
        )
        assert uploaded.status_code == 200
        analyzed = client.post(f"/api/sessions/{session_id}/analyze")
        assert analyzed.status_code == 200
        result = analyzed.json()["result"]
        assert abs(result["base_value"] + sum(result["contributions"].values()) - result["risk_probability"]) < 1e-10
        assert 0 <= result["risk_probability"] <= 1
        assert 0 <= result["mmse"] <= 30

        report = client.get(f"/api/sessions/{session_id}/report")
        assert report.status_code == 200
        assert report.json()["demo_mode"] is True

        missing_note = client.post(
            f"/api/sessions/{session_id}/review",
            json={"action": "override", "judgment": "Low", "note": ""},
        )
        assert missing_note.status_code == 422
        review = client.post(
            f"/api/sessions/{session_id}/review",
            json={"action": "override", "judgment": "Low", "note": "Clinician review for test."},
        )
        assert review.status_code == 200
        assert review.json()["audit"][0]["new_decision"] == "Low"
        assert review.json()["audit"][0]["action"] == "override"
        assert review.json()["audit"][0]["previous_decision"] == "Moderate"

        assert client.delete(f"/api/sessions/{session_id}").status_code == 200
        assert client.get(f"/api/sessions/{session_id}").status_code == 404


def test_samples_compare_and_clear_confirmation(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COG_SCREEN_DB", str(tmp_path / "test.sqlite3"))
    monkeypatch.setenv("COG_SCREEN_AUDIO", str(tmp_path / "audio"))
    with TestClient(app) as client:
        baseline = client.post("/api/samples", json={"case": "baseline"}).json()
        followup = client.post("/api/samples", json={"case": "followup"}).json()
        assert baseline["synthetic"] and followup["synthetic"]
        assert baseline["patient_id"] == followup["patient_id"]
        assert client.get(
            f"/api/compare?first={baseline['id']}&second={followup['id']}"
        ).status_code == 200

        other = client.post("/api/samples", json={"case": "standalone"}).json()
        assert client.get(f"/api/compare?first={baseline['id']}&second={other['id']}").status_code == 400
        assert client.request("DELETE", "/api/data", json={"confirmation": "wrong"}).status_code == 400
        cleared = client.request("DELETE", "/api/data", json={"confirmation": "CLEAR ALL LOCAL DATA"})
        assert cleared.status_code == 200
        assert cleared.json()["sessions_deleted"] == 3
