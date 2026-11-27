import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from backend.config import ROOT
from backend.db import audio_directory, connect, initialize_db, row_to_session
from backend.dataset_models import DatasetError, DatasetRuntime, get_dataset_runtime
from backend.text_prediction import TextPredictionError, get_text_runtime


MAX_DESCRIPTION_CHARS = 10000


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_db()
    yield


app = FastAPI(title="Non-Invasive Cognitive Screening", version="0.2.0", lifespan=lifespan)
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


class DescriptionUpdate(BaseModel):
    description: str = Field(min_length=1, max_length=MAX_DESCRIPTION_CHARS)

    @field_validator("description")
    @classmethod
    def strip_description(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Enter a picture description before saving")
        return cleaned


class TextPredictionRequest(BaseModel):
    description: str = Field(min_length=1, max_length=MAX_DESCRIPTION_CHARS)

    @field_validator("description")
    @classmethod
    def strip_description(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Enter a picture description before requesting a research prediction")
        return cleaned


class ClearRequest(BaseModel):
    confirmation: str


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_session(session_id: str) -> dict:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM sessions WHERE id = ? AND synthetic = 0",
            (session_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return row_to_session(row)


def dataset_runtime() -> DatasetRuntime:
    try:
        return get_dataset_runtime()
    except DatasetError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/dataset/subjects")
def list_dataset_subjects() -> list[dict]:
    return dataset_runtime().test_subjects()


@app.get("/api/dataset/subjects/{dataset_id}")
def get_dataset_subject(dataset_id: str) -> dict:
    try:
        return dataset_runtime().test_subject(dataset_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Test-set subject not found") from error


@app.get("/api/dataset/metrics")
def get_dataset_metrics() -> dict:
    return dataset_runtime().metrics


@app.get("/api/research/text-metrics")
def get_text_model_metrics() -> dict:
    try:
        return get_text_runtime().metrics
    except TextPredictionError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/research/text-prediction")
def predict_from_text(payload: TextPredictionRequest) -> dict:
    try:
        return get_text_runtime().predict(payload.description)
    except TextPredictionError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/sessions", status_code=201)
def create_session(payload: Intake) -> dict:
    session_id = str(uuid.uuid4())
    with connect() as connection:
        connection.execute(
            """INSERT INTO sessions
            (id, patient_id, age, sex, language, clinician, notes, description, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, '', ?)""",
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
def list_sessions(q: str = "", sort: Literal["newest", "oldest"] = "newest") -> list[dict]:
    order = {"newest": "created_at DESC", "oldest": "created_at ASC"}[sort]
    search = f"%{q.strip()}%"
    with connect() as connection:
        rows = connection.execute(
            f"""SELECT * FROM sessions
            WHERE synthetic = 0
              AND (patient_id LIKE ? OR clinician LIKE ? OR notes LIKE ? OR description LIKE ?)
            ORDER BY {order}""",
            (search, search, search, search),
        ).fetchall()
    return [row_to_session(row) for row in rows]


@app.get("/api/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    return get_session(session_id)


@app.put("/api/sessions/{session_id}/description")
def save_description(session_id: str, payload: DescriptionUpdate) -> dict:
    get_session(session_id)
    with connect() as connection:
        connection.execute(
            "UPDATE sessions SET description = ? WHERE id = ? AND synthetic = 0",
            (payload.description, session_id),
        )
    return get_session(session_id)


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    with connect() as connection:
        row = connection.execute(
            "SELECT audio_path FROM sessions WHERE id = ? AND synthetic = 0",
            (session_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Session not found")
        audio_path = row["audio_path"]
        connection.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    if audio_path:
        Path(audio_path).unlink(missing_ok=True)
    return {"deleted": True}


@app.delete("/api/data")
def clear_data(payload: ClearRequest) -> dict:
    if payload.confirmation != "CLEAR ALL LOCAL DATA":
        raise HTTPException(status_code=400, detail="Confirmation phrase did not match")
    with connect() as connection:
        count = connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        connection.execute("DELETE FROM sessions")
    audio_dir = audio_directory()
    if audio_dir.exists():
        for path in audio_dir.iterdir():
            if path.is_file():
                path.unlink()
    return {"cleared": True, "sessions_deleted": count}


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(ROOT / "frontend" / "index.html")
