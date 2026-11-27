import hashlib
import json
import pickle
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from backend.config import ROOT, load_config


TRAIN_CSV = ROOT / "data" / "Tencent_train_asr.csv"
TEST_CSV = ROOT / "data" / "Tencent_test_asr.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_ARTIFACT = ARTIFACTS_DIR / "dataset_models.joblib"
METRICS_FILE = ARTIFACTS_DIR / "metrics.json"
PIPELINE_VERSION = 1
RANDOM_STATE = 42
EXCLUDED_COLUMNS = {"id", "mmse", "ad", "CTP_MFCC", "CTP_TF-IDF"}


class DatasetError(RuntimeError):
    """Raised when the supplied dataset or its model artifacts are invalid."""


class VIFSelector(BaseEstimator, TransformerMixin):
    """Prune multicollinear columns using training-fold variance inflation factors."""

    def __init__(self, threshold: float = 10.0) -> None:
        self.threshold = threshold

    def fit(self, X: Any, y: Any = None) -> "VIFSelector":
        del y
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("VIFSelector requires a non-empty 2D feature matrix")
        active = np.ones(values.shape[1], dtype=bool)
        while int(active.sum()) > 1:
            working = values[:, active]
            centered = working - np.mean(working, axis=0)
            norms = np.linalg.norm(centered, axis=0)
            constant = np.flatnonzero(norms <= np.finfo(float).eps)
            if constant.size:
                active[np.flatnonzero(active)[constant[0]]] = False
                continue
            standardized = centered / norms
            rank = int(np.linalg.matrix_rank(standardized))
            if rank < standardized.shape[1]:
                _, _, right_vectors = np.linalg.svd(standardized, full_matrices=True)
                null_loadings = np.sum(np.square(right_vectors[rank:, :]), axis=0)
                drop_local = int(np.argmax(null_loadings))
                active[np.flatnonzero(active)[drop_local]] = False
                continue
            correlation = standardized.T @ standardized
            vifs = np.diag(np.linalg.inv(correlation))
            maximum = float(np.max(vifs))
            if maximum <= self.threshold:
                break
            drop_local = int(np.argmax(vifs))
            active[np.flatnonzero(active)[drop_local]] = False
        self.support_ = active
        self.n_features_in_ = values.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("The VIF input feature count differs from the fitted feature count")
        return values[:, self.support_]

    def get_support(self) -> np.ndarray:
        return self.support_.copy()


@dataclass
class DatasetRuntime:
    classifier: Pipeline
    mmse_regressor: Pipeline
    feature_columns: list[str]
    test_frame: pd.DataFrame
    metrics: dict[str, Any]
    fingerprint: str

    def test_subjects(self) -> list[dict[str, Any]]:
        test_features = _numeric_features(self.test_frame, self.feature_columns)
        mmse_predictions = self.mmse_regressor.predict(test_features)
        subjects: list[dict[str, Any]] = []
        for (_, row), prediction in zip(self.test_frame.iterrows(), mmse_predictions):
            subjects.append(
                {
                    "dataset_id": str(row["id"]),
                    "age": int(row["age"]),
                    "sex_code": str(row["sex"]),
                    "predicted_mmse": float(prediction),
                    "mmse_ground_truth_available": False,
                }
            )
        return subjects

    def test_subject(self, dataset_id: str) -> dict[str, Any]:
        matches = self.test_frame.loc[self.test_frame["id"].astype(str) == dataset_id]
        if matches.empty:
            raise KeyError(dataset_id)
        row = matches.iloc[0]
        features = _numeric_features(matches, self.feature_columns)
        prediction = float(self.mmse_regressor.predict(features)[0])
        return {
            "dataset_id": str(row["id"]),
            "age": int(row["age"]),
            "sex_code": str(row["sex"]),
            "predicted_mmse": prediction,
            "mmse_ground_truth_available": False,
        }


_runtime: DatasetRuntime | None = None
_runtime_lock = threading.Lock()


def _read_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise DatasetError(f"Required dataset file is missing: {path.name}")
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise DatasetError(f"Could not read {path.name}: {error}") from error
    if frame.empty:
        raise DatasetError(f"Dataset file contains no records: {path.name}")
    return frame


def _feature_columns(train_frame: pd.DataFrame, include_age_sex: bool) -> list[str]:
    excluded = set(EXCLUDED_COLUMNS)
    if not include_age_sex:
        excluded.update({"age", "sex"})
    columns = [column for column in train_frame.columns if column not in excluded]
    if not columns:
        raise DatasetError("No predictor columns remain after applying the dataset feature exclusions")
    for column in columns:
        converted = pd.to_numeric(train_frame[column], errors="coerce")
        if converted.notna().sum() == 0:
            raise DatasetError(f"Feature column has no numeric values: {column}")
    return columns


def _numeric_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")


def _load_frames(include_age_sex: bool) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_frame = _read_dataset(TRAIN_CSV)
    test_frame = _read_dataset(TEST_CSV)
    if list(train_frame.columns) != list(test_frame.columns):
        raise DatasetError("Train and test CSV files must have identical columns in the same order")
    required = {"id", "ad", "mmse", "age", "sex"}
    if not required.issubset(train_frame.columns):
        raise DatasetError("Both CSV files must include id, ad, mmse, age, and sex columns")
    if train_frame["id"].duplicated().any() or test_frame["id"].duplicated().any():
        raise DatasetError("Dataset IDs must be unique within each CSV split")
    if not test_frame["mmse"].isna().all():
        raise DatasetError("Test MMSE labels must be empty; test MMSE evaluation is not allowed")
    if train_frame["ad"].isna().any() or test_frame["ad"].isna().any():
        raise DatasetError("Classification labels cannot be missing")
    train_labels = set(pd.to_numeric(train_frame["ad"], errors="coerce").dropna().unique())
    test_labels = set(pd.to_numeric(test_frame["ad"], errors="coerce").dropna().unique())
    if train_labels != {0, 1} or test_labels != {0, 1}:
        raise DatasetError("The ad classification target must contain binary 0 and 1 labels in both splits")
    feature_columns = _feature_columns(train_frame, include_age_sex)
    return train_frame, test_frame, feature_columns


def _make_classifier_pipeline() -> Pipeline:
    selector = RFE(
        estimator=LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE),
        n_features_to_select=0.35,
        step=0.5,
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("rfe", selector),
            ("vif", VIFSelector(threshold=10.0)),
            ("classifier", LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE)),
        ]
    )


def _make_mmse_pipeline() -> Pipeline:
    selector = RFE(
        estimator=RandomForestRegressor(n_estimators=40, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1),
        n_features_to_select=0.35,
        step=0.5,
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("rfe", selector),
            ("vif", VIFSelector(threshold=10.0)),
            (
                "regressor",
                RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1),
            ),
        ]
    )


def _classifier_search(cv: StratifiedKFold) -> GridSearchCV:
    return GridSearchCV(
        estimator=_make_classifier_pipeline(),
        param_grid={
            "rfe__n_features_to_select": [0.2, 0.35, 0.5],
            "classifier__C": [0.1, 1.0, 10.0],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )


def _mmse_search(cv: KFold) -> GridSearchCV:
    return GridSearchCV(
        estimator=_make_mmse_pipeline(),
        param_grid={
            "rfe__n_features_to_select": [0.2, 0.35],
            "regressor__min_samples_leaf": [1, 2, 4],
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )


def _classification_metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "auc": float(roc_auc_score(labels, probabilities)),
    }


def _file_fingerprint(include_age_sex: bool) -> str:
    digest = hashlib.sha256()
    digest.update(f"pipeline={PIPELINE_VERSION};sklearn={sklearn.__version__};age_sex={include_age_sex}".encode())
    for path in (TRAIN_CSV, TEST_CSV):
        if not path.is_file():
            raise DatasetError(f"Required dataset file is missing: {path.name}")
        digest.update(path.name.encode())
        with path.open("rb") as dataset_file:
            for block in iter(lambda: dataset_file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _train_runtime(include_age_sex: bool, fingerprint: str) -> DatasetRuntime:
    train_frame, test_frame, feature_columns = _load_frames(include_age_sex)
    train_features = _numeric_features(train_frame, feature_columns)
    test_features = _numeric_features(test_frame, feature_columns)
    train_labels = pd.to_numeric(train_frame["ad"]).astype(int).to_numpy()
    test_labels = pd.to_numeric(test_frame["ad"]).astype(int).to_numpy()

    outer_classification_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_classification_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE + 1)
    classification_search = _classifier_search(inner_classification_cv)
    cv_probabilities = cross_val_predict(
        classification_search,
        train_features,
        train_labels,
        cv=outer_classification_cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    cv_predictions = (cv_probabilities >= 0.5).astype(int)
    classification_cv_metrics = _classification_metrics(train_labels, cv_predictions, cv_probabilities)

    final_classification_search = _classifier_search(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    )
    final_classification_search.fit(train_features, train_labels)
    classifier: Pipeline = final_classification_search.best_estimator_
    test_predictions = classifier.predict(test_features)
    test_probabilities = classifier.predict_proba(test_features)[:, 1]
    test_classification_metrics = _classification_metrics(test_labels, test_predictions, test_probabilities)

    train_mmse = pd.to_numeric(train_frame["mmse"], errors="coerce")
    mmse_labeled = train_mmse.notna()
    mmse_features = train_features.loc[mmse_labeled]
    mmse_labels = train_mmse.loc[mmse_labeled].astype(float).to_numpy()
    if len(mmse_labels) < 5 or np.any((mmse_labels < 0) | (mmse_labels > 30)):
        raise DatasetError("Training MMSE labels must include at least five values in the 0–30 range")
    outer_mmse_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_mmse_cv = KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE + 1)
    mmse_cv_search = _mmse_search(inner_mmse_cv)
    mmse_cv_predictions = cross_val_predict(
        mmse_cv_search,
        mmse_features,
        mmse_labels,
        cv=outer_mmse_cv,
        method="predict",
        n_jobs=1,
    )
    mmse_cv_rmse = float(np.sqrt(mean_squared_error(mmse_labels, mmse_cv_predictions)))

    final_mmse_search = _mmse_search(KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE))
    final_mmse_search.fit(mmse_features, mmse_labels)
    mmse_regressor: Pipeline = final_mmse_search.best_estimator_

    metrics: dict[str, Any] = {
        "dataset": "Tencent ASR",
        "train_rows": int(len(train_frame)),
        "test_rows": int(len(test_frame)),
        "features_used": int(len(feature_columns)),
        "age_sex_features_enabled": include_age_sex,
        "classification": {
            "positive_label": 1,
            "train_cross_validation": {
                "folds": 5,
                "method": "Nested stratified cross-validation; tuning uses training folds only",
                **classification_cv_metrics,
            },
            "test_evaluation": {
                "method": "Held-out test CSV; classification only",
                **test_classification_metrics,
            },
        },
        "mmse": {
            "train_rows_with_ground_truth": int(mmse_labeled.sum()),
            "cross_validation": {
                "folds": 5,
                "method": "Nested cross-validation on labeled training rows only",
                "rmse": mmse_cv_rmse,
            },
        },
        "model_selection": {
            "classification_best_parameters": final_classification_search.best_params_,
            "mmse_best_parameters": final_mmse_search.best_params_,
            "vif_threshold": 10.0,
            "rfe": "Recursive feature elimination fitted inside each training fold",
        },
    }
    return DatasetRuntime(classifier, mmse_regressor, feature_columns, test_frame, metrics, fingerprint)


def get_dataset_runtime() -> DatasetRuntime:
    global _runtime
    app_config = load_config()
    dataset_config = app_config.get("dataset_model", {})
    include_age_sex = bool(dataset_config.get("include_age_sex_features", False))
    fingerprint = _file_fingerprint(include_age_sex)
    with _runtime_lock:
        if _runtime is not None and _runtime.fingerprint == fingerprint:
            return _runtime

        if not MODEL_ARTIFACT.is_file() or not METRICS_FILE.is_file():
            raise DatasetError(
                "Saved dataset model artifacts or metrics are missing. Automatic training is disabled."
            )
        try:
            bundle = joblib.load(MODEL_ARTIFACT)
            metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, EOFError, json.JSONDecodeError, pickle.UnpicklingError) as error:
            raise DatasetError(f"Could not load the saved dataset model artifacts: {error}") from error

        if not isinstance(bundle, dict) or not {"fingerprint", "classifier", "mmse_regressor"}.issubset(bundle):
            raise DatasetError("Saved dataset model artifact is missing required models or metadata")
        if not isinstance(metrics, dict) or not isinstance(metrics.get("evaluation"), dict):
            raise DatasetError("Saved dataset metrics are missing evaluation results")
        if bundle.get("fingerprint") != fingerprint or metrics.get("fingerprint") != fingerprint:
            raise DatasetError(
                "Saved model artifacts do not match the current dataset or configuration. "
                "Automatic training is disabled; restore matching artifacts."
            )

        _, test_frame, feature_columns = _load_frames(include_age_sex)
        _runtime = DatasetRuntime(
            bundle["classifier"],
            bundle["mmse_regressor"],
            feature_columns,
            test_frame,
            metrics["evaluation"],
            fingerprint,
        )
        return _runtime
