import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from backend.config import ROOT, load_config, risk_band
from backend.db import audio_directory, connect, initialize_db, row_to_session
from backend.features import extract_features
from backend.models.factory import build_model


model = build_model()
config = load_config()
MAX_AUDIO_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_db()
    yield


app = FastAPI(title="Non-Invasive Cognitive Screening", version="0.1.0", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=str(ROOT / "assets"), check_dir=False), name="assets")
app.mount("/frontend", StaticFiles(directory=str(ROOT / "frontend")), name="frontend")


class Intake(BaseModel):
    patient_id: str = Field(min_length=1, max_length=80)
    age: int = Field(ge=18, le=120)
    sex: Literal["Female", "Male", "Another identity", "Prefer not to say"]
    language: str = Field(min_length=1, max_length=80)
    clinician: str = Field(min_length=1, max_length=100)
    notes: str = Field(default="", max_length=2000)

    @field_validator("patient_id", "language", "clinician")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("This field cannot be blank")
        return cleaned


class SampleRequest(BaseModel):
    case: Literal["baseline", "followup", "standalone"] = "standalone"


class ReviewRequest(BaseModel):
    action: Literal["accept", "override"]
    judgment: Literal["Low", "Moderate", "High"] | None = None
    note: str = Field(default="", max_length=2000)

    @field_validator("note")
    @classmethod
    def strip_note(cls, value: str) -> str:
        return value.strip()


class ClearRequest(BaseModel):
    confirmation: str


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_session(session_id: str) -> dict:
    with connect() as connection:
        row = connection.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return row_to_session(row)


def save_result(session_id: str, features: dict[str, float]) -> dict:
    prediction = model.predict(features)
    risk = float(prediction["risk_probability"])
    mmse = float(prediction["mmse"])
    base = float(prediction["base_value"])
    contributions = prediction["contributions"]
    if not 0 <= risk <= 1 or not 0 <= mmse <= 30:
        raise HTTPException(status_code=500, detail="Model returned scores outside the supported ranges")
    if abs(base + sum(float(value) for value in contributions.values()) - risk) > 1e-8:
        raise HTTPException(status_code=500, detail="Model contributions do not sum to the model output")
    result = {
        "risk_probability": risk,
        "mmse": mmse,
        "base_value": base,
        "contributions": contributions,
        "risk_band": risk_band(risk, config),
        "risk_threshold_label": config["risk_thresholds"]["label"],
        "model_backend": config["MODEL_BACKEND"],
    }
    with connect() as connection:
        connection.execute(
            "UPDATE sessions SET features = ?, result = ? WHERE id = ?",
            (json.dumps(features), json.dumps(result), session_id),
        )
    return result


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model_backend": config["MODEL_BACKEND"]}


@app.get("/api/config")
def get_config() -> dict:
    return {
        "model_backend": config["MODEL_BACKEND"],
        "risk_thresholds": config["risk_thresholds"],
        "demo_mode": config["MODEL_BACKEND"] == "stub",
    }


@app.post("/api/sessions", status_code=201)
def create_session(payload: Intake) -> dict:
    session_id = str(uuid.uuid4())
    with connect() as connection:
        connection.execute(
            """INSERT INTO sessions
            (id, patient_id, age, sex, language, clinician, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                payload.patient_id,
                payload.age,
                payload.sex,
                payload.language,
                payload.clinician,
                payload.notes.strip(),
                now_iso(),
            ),
        )
    return get_session(session_id)


@app.get("/api/sessions")
def list_sessions(q: str = "", sort: Literal["newest", "oldest", "risk"] = "newest") -> list[dict]:
    order = {"newest": "created_at DESC", "oldest": "created_at ASC", "risk": "json_extract(result, '$.risk_probability') DESC"}[sort]
    search = f"%{q.strip()}%"
    with connect() as connection:
        rows = connection.execute(
            f"SELECT * FROM sessions WHERE patient_id LIKE ? OR clinician LIKE ? ORDER BY {order}",
            (search, search),
        ).fetchall()
    return [row_to_session(row) for row in rows]


@app.get("/api/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    session = get_session(session_id)
    with connect() as connection:
        entries = connection.execute(
            "SELECT timestamp, who, previous_decision, new_decision, action, note FROM audit_log WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    session["audit"] = [dict(entry) for entry in entries]
    return session


@app.put("/api/sessions/{session_id}/audio")
async def upload_audio(session_id: str, request: Request) -> dict:
    session = get_session(session_id)
    if session["synthetic"]:
        raise HTTPException(status_code=409, detail="Synthetic sessions cannot accept recordings")
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="The recording is empty")
    if len(body) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording exceeds the 25 MB limit")
    content_type = request.headers.get("content-type", "").split(";")[0]
    if not content_type.startswith("audio/") and content_type != "application/octet-stream":
        raise HTTPException(status_code=415, detail="Upload must be an audio recording")
    directory = audio_directory()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{session_id}.webm"
    destination.write_bytes(body)
    with connect() as connection:
        connection.execute("UPDATE sessions SET audio_path = ? WHERE id = ?", (str(destination), session_id))
    return {"saved": True, "bytes": len(body)}


@app.post("/api/sessions/{session_id}/analyze")
def analyze_session(session_id: str) -> dict:
    session = get_session(session_id)
    if not session["synthetic"] and not session["audio_path"]:
        raise HTTPException(status_code=409, detail="Record and save audio before processing this session")
    try:
        features = extract_features(Path(session["audio_path"]) if session["audio_path"] else None)
        result = save_result(session_id, features)
    except NotImplementedError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    return {"features": features, "result": result, "synthetic": session["synthetic"]}


@app.post("/api/samples", status_code=201)
def create_sample(payload: SampleRequest) -> dict:
    session_id = str(uuid.uuid4())
    patient_id = "SYNTH-014" if payload.case in {"baseline", "followup"} else f"SYNTH-{uuid.uuid4().hex[:6].upper()}"
    with connect() as connection:
        connection.execute(
            """INSERT INTO sessions
            (id, patient_id, age, sex, language, clinician, notes, created_at, synthetic)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)""",
            (
                session_id,
                patient_id,
                72 if payload.case != "standalone" else 68,
                "Prefer not to say",
                "English",
                "Demo clinician",
                f"SYNTHETIC demonstration case: {payload.case}. No patient data.",
                now_iso(),
            ),
        )
    features = extract_features(None)
    save_result(session_id, features)
    return get_session(session_id)


@app.post("/api/sessions/{session_id}/review")
def review_session(session_id: str, payload: ReviewRequest) -> dict:
    session = get_session(session_id)
    if not session["result"]:
        raise HTTPException(status_code=409, detail="Process the session before clinician review")
    if payload.action == "override":
        if not payload.judgment:
            raise HTTPException(status_code=422, detail="Choose a clinician judgment to override the suggestion")
        if not payload.note:
            raise HTTPException(status_code=422, detail="A note is required when overriding the suggestion")
        judgment = payload.judgment
    else:
        judgment = session["result"]["risk_band"]
    decision = {
        "action": payload.action,
        "judgment": judgment,
        "suggestion": session["result"]["risk_band"],
        "note": payload.note,
        "timestamp": now_iso(),
        "who": session["clinician"],
    }
    with connect() as connection:
        connection.execute("UPDATE sessions SET clinician_decision = ? WHERE id = ?", (json.dumps(decision), session_id))
        connection.execute(
            """INSERT INTO audit_log
            (session_id, timestamp, who, previous_decision, new_decision, action, note)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                decision["timestamp"],
                session["clinician"],
                session["clinician_decision"]["judgment"] if session["clinician_decision"] else session["result"]["risk_band"],
                judgment,
                payload.action,
                payload.note,
            ),
        )
    return session_detail(session_id)


@app.get("/api/compare")
def compare_sessions(first: str, second: str) -> dict:
    left = get_session(first)
    right = get_session(second)
    if left["patient_id"].casefold() != right["patient_id"].casefold():
        raise HTTPException(status_code=400, detail="Compare sessions for the same patient ID only")
    return {"first": session_detail(first), "second": session_detail(second)}


@app.get("/api/sessions/{session_id}/report")
def session_report(session_id: str) -> dict:
    session = session_detail(session_id)
    if not session["result"]:
        raise HTTPException(status_code=409, detail="Process the session before exporting a report")
    return {
        "session": session,
        "demo_mode": config["MODEL_BACKEND"] == "stub",
        "disclaimer": "Screening decision support only. This prototype is not a diagnosis. Final medical decisions remain with the clinician.",
    }


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    session = get_session(session_id)
    if session["audio_path"]:
        Path(session["audio_path"]).unlink(missing_ok=True)
    with connect() as connection:
        connection.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    return {"deleted": True}


@app.delete("/api/data")
def clear_data(payload: ClearRequest) -> dict:
    if payload.confirmation != "CLEAR ALL LOCAL DATA":
        raise HTTPException(status_code=400, detail="Confirmation phrase did not match")
    audio_dir = audio_directory()
    with connect() as connection:
        count = connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        connection.execute("DELETE FROM sessions")
    if audio_dir.exists():
        for path in audio_dir.iterdir():
            if path.is_file():
                path.unlink()
    return {"cleared": True, "sessions_deleted": count}


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(ROOT / "frontend" / "index.html")
