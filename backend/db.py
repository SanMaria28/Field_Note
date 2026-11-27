import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from backend.config import ROOT


def database_path() -> Path:
    return Path(os.getenv("COG_SCREEN_DB", str(ROOT / "data" / "screening.sqlite3")))


def audio_directory() -> Path:
    return Path(os.getenv("COG_SCREEN_AUDIO", str(ROOT / "data" / "audio")))


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_db() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                age INTEGER NOT NULL,
                sex TEXT NOT NULL,
                language TEXT NOT NULL,
                clinician TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                synthetic INTEGER NOT NULL DEFAULT 0,
                audio_path TEXT,
                features TEXT,
                result TEXT,
                clinician_decision TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_patient ON sessions(patient_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_at);
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                timestamp TEXT NOT NULL,
                who TEXT NOT NULL,
                previous_decision TEXT,
                new_decision TEXT NOT NULL,
                action TEXT NOT NULL DEFAULT 'accept',
                note TEXT NOT NULL
            );
            """
        )
        session_columns = {row["name"] for row in connection.execute("PRAGMA table_info(sessions)")}
        if "description" not in session_columns:
            connection.execute(
                "ALTER TABLE sessions ADD COLUMN description TEXT NOT NULL DEFAULT ''"
            )
        audit_columns = {row["name"] for row in connection.execute("PRAGMA table_info(audit_log)")}
        if "action" not in audit_columns:
            connection.execute("ALTER TABLE audit_log ADD COLUMN action TEXT NOT NULL DEFAULT 'accept'")


def row_to_session(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    for field in ("features", "result", "clinician_decision", "audio_path", "synthetic"):
        result.pop(field, None)
    return result
