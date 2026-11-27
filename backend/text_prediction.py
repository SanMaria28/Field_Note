import hashlib
import json
import pickle
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import ROOT


TRAIN_CSV = ROOT / "data" / "Tencent_train_asr.csv"
TEST_CSV = ROOT / "data" / "Tencent_test_asr.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_ARTIFACT = ARTIFACTS_DIR / "text_research_model.joblib"
METRICS_FILE = ARTIFACTS_DIR / "text_research_metrics.json"
FEATURE_COLUMNS = ("CTP_Word Num",)
TARGET_COLUMN = "ad"
PIPELINE_VERSION = 1
RANDOM_STATE = 42
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
TOKENIZATION_DEFINITION = (
    "Count Unicode letter/number runs as tokens; internal straight or curly apostrophes "
    "keep a token together. Hyphens and other punctuation separate tokens."
)


class TextPredictionError(RuntimeError):
    """Raised when the separate research text model cannot be used."""


@dataclass
class TextPredictionRuntime:
    pipeline: Pipeline
    metrics: dict[str, Any]
    fingerprint: str

    def predict(self, description: str) -> dict[str, Any]:
        features = extract_text_features(description)
        feature_frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        predicted_label = int(self.pipeline.predict(feature_frame)[0])
        return {
            "target": TARGET_COLUMN,
            "predicted_label": predicted_label,
            "features": features,
            "research_only": True,
        }


_runtime: TextPredictionRuntime | None = None
_runtime_lock = threading.Lock()


def extract_text_features(description: str) -> dict[str, int]:
    if not isinstance(description, str):
        raise ValueError("Description must be text")
    word_count = len(TOKEN_PATTERN.findall(description))
    if word_count == 0:
        raise ValueError("Description must contain at least one word")
    return {"CTP_Word Num": word_count}


def _file_fingerprint() -> str:
    digest = hashlib.sha256()
    contract = {
        "pipeline_version": PIPELINE_VERSION,
        "sklearn": sklearn.__version__,
        "target": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "tokenization": TOKENIZATION_DEFINITION,
        "preprocessing": "StandardScaler followed by LogisticRegression(C=1.0, solver=liblinear)",
    }
    digest.update(json.dumps(contract, sort_keys=True).encode())
    for path in (TRAIN_CSV, TEST_CSV):
        if not path.is_file():
            raise TextPredictionError(f"Required dataset file is missing: {path.name}")
        digest.update(path.name.encode())
        with path.open("rb") as dataset_file:
            for block in iter(lambda: dataset_file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _read_split(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise TextPredictionError(f"Required dataset file is missing: {path.name}")
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise TextPredictionError(f"Could not read {path.name}: {error}") from error
    required = {*FEATURE_COLUMNS, TARGET_COLUMN}
    if frame.empty or not required.issubset(frame.columns):
        raise TextPredictionError(
            f"{path.name} must contain rows and columns {', '.join((*FEATURE_COLUMNS, TARGET_COLUMN))}"
        )
    return frame


def _features(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    features = frame.loc[:, list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any() or (features < 0).any().any():
        raise TextPredictionError(f"{split_name} contains missing or invalid text feature values")
    return features


def _labels(frame: pd.DataFrame, split_name: str) -> np.ndarray:
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise TextPredictionError(f"{split_name} target '{TARGET_COLUMN}' must contain binary 0 and 1 labels")
    return labels.astype(int).to_numpy()


def train_text_model() -> dict[str, Any]:
    train_frame = _read_split(TRAIN_CSV)
    test_frame = _read_split(TEST_CSV)
    train_features = _features(train_frame, "Training split")
    test_features = _features(test_frame, "Held-out test split")
    train_labels = _labels(train_frame, "Training split")
    test_labels = _labels(test_frame, "Held-out test split")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(train_features, train_labels)
    predictions = pipeline.predict(test_features)
    probabilities = pipeline.predict_proba(test_features)[:, 1]
    fingerprint = _file_fingerprint()
    metrics: dict[str, Any] = {
        "model": "research-only word-count logistic regression",
        "target": TARGET_COLUMN,
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_definitions": {
            "CTP_Word Num": TOKENIZATION_DEFINITION,
        },
        "training_rows": int(len(train_frame)),
        "held_out_test_rows": int(len(test_frame)),
        "held_out_test_evaluation": {
            "method": "Fit on the training CSV only; evaluate once on the held-out test CSV",
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(test_labels, predictions)),
            "f1": float(f1_score(test_labels, predictions, pos_label=1, zero_division=0)),
            "auc": float(roc_auc_score(test_labels, probabilities)),
            "confusion_matrix_label_order": [0, 1],
            "confusion_matrix": confusion_matrix(test_labels, predictions, labels=[0, 1]).tolist(),
        },
        "limitations": [
            "Only word count is used; no acoustic features or inferred linguistic annotations are used.",
            "Sentence count is excluded because the source sentence-segmentation rules are undocumented.",
            "The supplied CSV does not document its original word-tokenization procedure, and contains no raw transcripts to verify parity.",
            "The held-out labels are dataset evaluation targets, not clinical validation.",
            "The test CSV has no MMSE labels, so this text model does not predict or evaluate MMSE.",
        ],
        "fingerprint": fingerprint,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "fingerprint": fingerprint,
            "feature_columns": list(FEATURE_COLUMNS),
            "pipeline": pipeline,
        },
        MODEL_ARTIFACT,
    )
    METRICS_FILE.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    global _runtime
    with _runtime_lock:
        _runtime = TextPredictionRuntime(pipeline, metrics, fingerprint)
    return metrics


def get_text_runtime() -> TextPredictionRuntime:
    global _runtime
    fingerprint = _file_fingerprint()
    with _runtime_lock:
        if _runtime is not None and _runtime.fingerprint == fingerprint:
            return _runtime

        if not MODEL_ARTIFACT.is_file() or not METRICS_FILE.is_file():
            raise TextPredictionError(
                "The research-only text model is not trained. Run `python -m backend.train_text_model`."
            )
        try:
            bundle = joblib.load(MODEL_ARTIFACT)
            metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, EOFError, ValueError, pickle.UnpicklingError) as error:
            raise TextPredictionError(f"Could not load the research-only text model: {error}") from error

        if (
            not isinstance(bundle, dict)
            or bundle.get("fingerprint") != fingerprint
            or bundle.get("feature_columns") != list(FEATURE_COLUMNS)
            or not isinstance(bundle.get("pipeline"), Pipeline)
        ):
            raise TextPredictionError(
                "The research-only text model does not match the current dataset or feature contract. "
                "Run `python -m backend.train_text_model`."
            )
        if (
            not isinstance(metrics, dict)
            or metrics.get("fingerprint") != fingerprint
            or metrics.get("feature_columns") != list(FEATURE_COLUMNS)
        ):
            raise TextPredictionError("Research-only text model metrics are missing or do not match the model")

        _runtime = TextPredictionRuntime(bundle["pipeline"], metrics, fingerprint)
        return _runtime
