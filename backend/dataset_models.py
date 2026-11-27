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
import shap
import sklearn
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from backend.config import ROOT, load_config


TRAIN_CSV = ROOT / "data" / "Tencent_train_asr.csv"
TEST_CSV = ROOT / "data" / "Tencent_test_asr.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_ARTIFACT = ARTIFACTS_DIR / "dataset_models.joblib"
METRICS_FILE = ARTIFACTS_DIR / "metrics.json"
PIPELINE_VERSION = 2
RANDOM_STATE = 42
N_SPLITS = 5
EXCLUDED_COLUMNS = {"id", "mmse", "ad", "CTP_MFCC", "CTP_TF-IDF"}
ARRAY_NUMBER_PATTERN = re.compile(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?")


class DatasetError(RuntimeError):
    """Raised when the supplied dataset or its model artifacts are invalid."""


def _set_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_array_stats(series: pd.Series, prefix: str) -> pd.DataFrame:
    """Parse stringified numeric arrays (e.g. CTP_MFCC, CTP_TF-IDF) into summary stats."""
    means: list[float] = []
    stds: list[float] = []
    maxs: list[float] = []
    for val in series:
        nums = [float(x) for x in ARRAY_NUMBER_PATTERN.findall(str(val))]
        if nums:
            arr = np.asarray(nums, dtype=np.float64)
            means.append(float(np.mean(arr)))
            stds.append(float(np.std(arr)))
            maxs.append(float(np.max(arr)))
        else:
            means.append(float("nan"))
            stds.append(float("nan"))
            maxs.append(float("nan"))
    return pd.DataFrame(
        {
            f"{prefix}_mean": means,
            f"{prefix}_std": stds,
            f"{prefix}_max": maxs,
        }
    )


def build_feature_matrix(frame: pd.DataFrame, include_age_sex: bool = False) -> pd.DataFrame:
    """Construct the tabular predictor matrix including parsed MFCC and TF-IDF statistics."""
    drop_cols = set(EXCLUDED_COLUMNS)
    if not include_age_sex:
        drop_cols.update({"sex", "age"})

    numeric_df = frame.drop(columns=[col for col in drop_cols if col in frame.columns]).copy()
    for col in numeric_df.columns:
        numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce")

    parts = [numeric_df.reset_index(drop=True)]
    if "CTP_MFCC" in frame.columns:
        parts.append(extract_array_stats(frame["CTP_MFCC"], "CTP_MFCC"))
    if "CTP_TF-IDF" in frame.columns:
        parts.append(extract_array_stats(frame["CTP_TF-IDF"], "CTP_TFIDF"))
    return pd.concat(parts, axis=1)


class ClinicalPreprocessor:
    """
    Fits Median Imputation, Zero-Variance & Pearson Multicollinearity Filtering,
    StandardScaler, and Recursive Feature Elimination (RFE) strictly inside a training fold.
    """

    def __init__(self, corr_threshold: float = 0.85, n_features: int = 25) -> None:
        self.corr_threshold = corr_threshold
        self.n_features = n_features
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        self.input_columns: list[str] = []
        self.kept_after_corr: list[str] = []
        self.rfe: RFE | None = None
        self.selected_feature_names: list[str] = []

    def fit_transform(self, X_df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        self.input_columns = list(X_df.columns)
        X_imp = pd.DataFrame(
            self.imputer.fit_transform(X_df.loc[:, self.input_columns]),
            columns=self.input_columns,
        )
        non_const = X_imp.columns[X_imp.std(ddof=0) > 1e-8]
        X_imp = X_imp[non_const]
        if X_imp.shape[1] == 0:
            raise DatasetError("No non-constant numeric features remain after imputation")

        corr_matrix = X_imp.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > self.corr_threshold)]
        self.kept_after_corr = [col for col in X_imp.columns if col not in to_drop]

        X_uncorr = X_imp[self.kept_after_corr].to_numpy(dtype=np.float64)
        X_scaled = self.scaler.fit_transform(X_uncorr)

        n_sel = min(self.n_features, X_scaled.shape[1])
        base_est = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
        self.rfe = RFE(estimator=base_est, n_features_to_select=n_sel, step=5)
        X_sel = self.rfe.fit_transform(X_scaled, y)
        self.selected_feature_names = [
            name for name, keep in zip(self.kept_after_corr, self.rfe.support_) if keep
        ]
        return X_sel

    def transform(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.rfe is None:
            raise DatasetError("ClinicalPreprocessor must be fitted before transform")
        X_imp = pd.DataFrame(
            self.imputer.transform(X_df.loc[:, self.input_columns]),
            columns=self.input_columns,
        )
        X_uncorr = X_imp[self.kept_after_corr].to_numpy(dtype=np.float64)
        X_scaled = self.scaler.transform(X_uncorr)
        return self.rfe.transform(X_scaled)

    def imputed_row(self, X_df: pd.DataFrame) -> dict[str, float]:
        X_imp = pd.DataFrame(
            self.imputer.transform(X_df.loc[:, self.input_columns]),
            columns=self.input_columns,
        )
        row = X_imp.iloc[0]
        return {name: float(row[name]) for name in self.selected_feature_names}


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.4) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class MultiTaskResidualMLP(nn.Module):
    """Deep tabular residual MLP predicting binary AD risk and continuous MMSE (0-30)."""

    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.4) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.res_block = ResidualBlock(hidden_dim, dropout=dropout)
        self.cls_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x)
        h = self.res_block(h)
        logits = self.cls_head(h).squeeze(-1)
        mmse_pred = torch.sigmoid(self.reg_head(h).squeeze(-1)) * 30.0
        return logits, mmse_pred


def train_residual_mlp(
    X_tr: np.ndarray,
    y_tr_cls: np.ndarray,
    y_tr_reg: np.ndarray,
    epochs: int = 120,
    lr: float = 1e-3,
    device: torch.device | None = None,
) -> MultiTaskResidualMLP:
    if device is None:
        device = _select_device()
    torch.manual_seed(RANDOM_STATE)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)

    model = MultiTaskResidualMLP(X_tr.shape[1], hidden_dim=64, dropout=0.4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    bce_loss = nn.BCEWithLogitsLoss()
    huber_loss = nn.SmoothL1Loss(reduction="none")

    dataset = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr_cls, dtype=torch.float32),
        torch.tensor(y_tr_reg, dtype=torch.float32),
    )
    n_samples = len(dataset)
    batch_size = min(16, n_samples)
    drop_last = n_samples >= 16 or (n_samples > 2 and n_samples % batch_size == 1)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last)

    model.train()
    for _ in range(epochs):
        for bx, by_c, by_r in loader:
            if bx.shape[0] < 2:
                continue
            bx, by_c, by_r = bx.to(device), by_c.to(device), by_r.to(device)
            optimizer.zero_grad()
            logits, mmse_pred = model(bx)
            loss_c = bce_loss(logits, by_c)

            valid = ~torch.isnan(by_r)
            if valid.sum() > 0:
                loss_r = huber_loss(mmse_pred[valid] / 30.0, by_r[valid] / 30.0).mean()
            else:
                loss_r = 0.0

            loss = loss_c + 0.5 * loss_r
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model.cpu()


def _mlp_from_fold(fold: dict[str, Any]) -> MultiTaskResidualMLP:
    model = MultiTaskResidualMLP(
        in_features=int(fold["mlp_in_features"]),
        hidden_dim=int(fold.get("mlp_hidden_dim", 64)),
        dropout=float(fold.get("mlp_dropout", 0.4)),
    )
    model.load_state_dict(fold["mlp_state_dict"])
    model.eval()
    return model


def _extract_tree_shap_1d(explainer: shap.TreeExplainer, row: np.ndarray) -> tuple[float, np.ndarray]:
    raw_sv = explainer.shap_values(row)
    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[-1], dtype=np.float64)[0]
    else:
        arr = np.asarray(raw_sv, dtype=np.float64)
        if arr.ndim == 3:
            sv = arr[0, :, -1]
        else:
            sv = arr[0]

    ev = explainer.expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(ev, dtype=np.float64).ravel()
        base_value = float(ev_arr[-1])
    else:
        base_value = float(ev)
    return base_value, sv


def _extract_tree_shap_batch(explainer: shap.TreeExplainer, matrix: np.ndarray) -> np.ndarray:
    raw_sv = explainer.shap_values(matrix)
    if isinstance(raw_sv, list):
        return np.asarray(raw_sv[-1], dtype=np.float64)
    arr = np.asarray(raw_sv, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, -1]
    return arr


def _compute_mlp_shap_1d(
    model: MultiTaskResidualMLP,
    background: np.ndarray,
    row: np.ndarray,
    head: str,
) -> tuple[float, np.ndarray]:
    """Compute local SHAP attributions for either the MLP AD probability head or MMSE head."""
    model.eval()

    def predict_fn(data: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.tensor(data, dtype=torch.float32)
            logits, mmse_pred = model(tensor)
            if head == "mmse":
                return mmse_pred.numpy()
            return torch.sigmoid(logits).numpy()

    bg_count = min(25, len(background))
    bg_indices = np.linspace(0, len(background) - 1, bg_count, dtype=int)
    bg_sample = background[bg_indices]
    explainer = shap.KernelExplainer(predict_fn, bg_sample)
    sv = np.asarray(explainer.shap_values(row, nsamples=100, silent=True), dtype=np.float64).ravel()
    base_value = float(np.asarray(explainer.expected_value, dtype=np.float64).ravel()[0])
    return base_value, sv


@dataclass
class DatasetRuntime:
    folds: list[dict[str, Any]]
    kept_columns: list[str]
    test_frame: pd.DataFrame
    test_feature_matrix: pd.DataFrame
    metrics: dict[str, Any]
    fingerprint: str

    def _predict_row(self, raw_row_df: pd.DataFrame) -> dict[str, Any]:
        rf_probs: list[float] = []
        xgb_probs: list[float] = []
        mlp_probs: list[float] = []
        mlp_mmses: list[float] = []

        for fold in self.folds:
            prep: ClinicalPreprocessor = fold["preprocessor"]
            X_row = prep.transform(raw_row_df)
            rf_probs.append(float(fold["rf"].predict_proba(X_row)[0, 1]))
            xgb_probs.append(float(fold["xgb"].predict_proba(X_row)[0, 1]))
            mlp = _mlp_from_fold(fold)
            with torch.no_grad():
                logits, mmse = mlp(torch.tensor(X_row, dtype=torch.float32))
                mlp_probs.append(float(torch.sigmoid(logits)[0].item()))
                mlp_mmses.append(float(mmse[0].item()))

        rf_prob = float(np.mean(rf_probs))
        xgb_prob = float(np.mean(xgb_probs))
        mlp_prob = float(np.mean(mlp_probs))
        mlp_mmse = float(np.mean(mlp_mmses))

        return {
            "random_forest": {
                "ad_probability": rf_prob,
                "predicted_ad": int(rf_prob >= 0.5),
            },
            "xgboost": {
                "ad_probability": xgb_prob,
                "predicted_ad": int(xgb_prob >= 0.5),
            },
            "residual_mlp": {
                "ad_probability": mlp_prob,
                "predicted_ad": int(mlp_prob >= 0.5),
                "predicted_mmse": mlp_mmse,
            },
        }

    def _explain_row(self, raw_row_df: pd.DataFrame) -> dict[str, Any]:
        # 1. Ensemble-averaged XGBoost TreeExplainer SHAP across all 5 folds
        xgb_shap_sum: dict[str, float] = {}
        xgb_raw_vals: dict[str, float | None] = {}
        xgb_scaled_vals: dict[str, float] = {}
        xgb_base_sum = 0.0
        n_folds = len(self.folds)

        for fold in self.folds:
            prep: ClinicalPreprocessor = fold["preprocessor"]
            X_row = prep.transform(raw_row_df)
            imputed = prep.imputed_row(raw_row_df)
            explainer = shap.TreeExplainer(fold["xgb"])
            base_val, sv = _extract_tree_shap_1d(explainer, X_row)
            xgb_base_sum += base_val / n_folds

            for idx, feat in enumerate(prep.selected_feature_names):
                xgb_shap_sum[feat] = xgb_shap_sum.get(feat, 0.0) + float(sv[idx]) / n_folds
                raw_val = raw_row_df[feat].iloc[0] if feat in raw_row_df.columns else np.nan
                xgb_raw_vals[feat] = None if pd.isna(raw_val) else float(raw_val)
                if feat not in xgb_scaled_vals:
                    xgb_scaled_vals[feat] = float(X_row[0, idx])
                if xgb_raw_vals[feat] is None and feat in imputed:
                    xgb_raw_vals[feat] = float(imputed[feat])

        xgb_base = float(xgb_base_sum)
        xgb_output = float(xgb_base + sum(xgb_shap_sum.values()))
        xgb_contributions = sorted(
            [
                {
                    "feature": feat,
                    "shap_value": float(val),
                    "abs_shap": float(abs(val)),
                    "raw_value": xgb_raw_vals.get(feat),
                    "scaled_value": xgb_scaled_vals.get(feat, 0.0),
                    "direction": "increases_ad_risk" if val >= 0 else "decreases_ad_risk",
                }
                for feat, val in xgb_shap_sum.items()
            ],
            key=lambda item: item["abs_shap"],
            reverse=True,
        )

        # 2. Multi-Task Residual MLP SHAP (KernelExplainer averaged across folds for AD probability & MMSE)
        mlp_ad_shap_sum: dict[str, float] = {}
        mlp_mmse_shap_sum: dict[str, float] = {}
        mlp_ad_base_sum = 0.0
        mlp_mmse_base_sum = 0.0

        for fold in self.folds:
            prep = fold["preprocessor"]
            X_row = prep.transform(raw_row_df)
            bg = fold["X_tr"]
            mlp = _mlp_from_fold(fold)

            ad_base, ad_sv = _compute_mlp_shap_1d(mlp, bg, X_row, head="ad")
            mmse_base, mmse_sv = _compute_mlp_shap_1d(mlp, bg, X_row, head="mmse")
            mlp_ad_base_sum += ad_base / n_folds
            mlp_mmse_base_sum += mmse_base / n_folds

            for idx, feat in enumerate(prep.selected_feature_names):
                mlp_ad_shap_sum[feat] = mlp_ad_shap_sum.get(feat, 0.0) + float(ad_sv[idx]) / n_folds
                mlp_mmse_shap_sum[feat] = mlp_mmse_shap_sum.get(feat, 0.0) + float(mmse_sv[idx]) / n_folds

        mlp_ad_base = float(mlp_ad_base_sum)
        mlp_ad_output = float(mlp_ad_base + sum(mlp_ad_shap_sum.values()))
        mlp_ad_contributions = sorted(
            [
                {
                    "feature": feat,
                    "shap_value": float(val),
                    "abs_shap": float(abs(val)),
                    "raw_value": xgb_raw_vals.get(feat),
                    "scaled_value": xgb_scaled_vals.get(feat, 0.0),
                    "direction": "increases_ad_risk" if val >= 0 else "decreases_ad_risk",
                }
                for feat, val in mlp_ad_shap_sum.items()
            ],
            key=lambda item: item["abs_shap"],
            reverse=True,
        )

        mlp_mmse_base = float(mlp_mmse_base_sum)
        mlp_mmse_output = float(mlp_mmse_base + sum(mlp_mmse_shap_sum.values()))
        mlp_mmse_contributions = sorted(
            [
                {
                    "feature": feat,
                    "shap_value": float(val),
                    "abs_shap": float(abs(val)),
                    "raw_value": xgb_raw_vals.get(feat),
                    "scaled_value": xgb_scaled_vals.get(feat, 0.0),
                    "direction": "increases_mmse" if val >= 0 else "decreases_mmse",
                }
                for feat, val in mlp_mmse_shap_sum.items()
            ],
            key=lambda item: item["abs_shap"],
            reverse=True,
        )

        return {
            "xgboost_ad": {
                "model": "XGBoost (5-fold TreeExplainer)",
                "unit": "log-odds",
                "base_value": xgb_base,
                "output_value": xgb_output,
                "contributions": xgb_contributions,
            },
            "mlp_ad": {
                "model": "Multi-Task Residual MLP (AD Probability)",
                "unit": "probability",
                "base_value": mlp_ad_base,
                "output_value": mlp_ad_output,
                "contributions": mlp_ad_contributions,
            },
            "mlp_mmse": {
                "model": "Multi-Task Residual MLP (MMSE Score)",
                "unit": "mmse_points",
                "base_value": mlp_mmse_base,
                "output_value": mlp_mmse_output,
                "contributions": mlp_mmse_contributions,
            },
        }

    def test_subjects(self) -> list[dict[str, Any]]:
        subjects: list[dict[str, Any]] = []
        for idx, row in self.test_frame.iterrows():
            raw_row_df = self.test_feature_matrix.iloc[[idx]]
            preds = self._predict_row(raw_row_df)
            subjects.append(
                {
                    "dataset_id": str(row["id"]),
                    "age": int(row["age"]),
                    "sex_code": str(row["sex"]),
                    "actual_ad": int(row["ad"]),
                    "predicted_ad": preds["residual_mlp"]["predicted_ad"],
                    "predicted_ad_probability": preds["residual_mlp"]["ad_probability"],
                    "predicted_mmse": preds["residual_mlp"]["predicted_mmse"],
                    "models": preds,
                    "mmse_ground_truth_available": False,
                }
            )
        return subjects

    def test_subject(self, dataset_id: str, include_shap: bool = True) -> dict[str, Any]:
        matches = self.test_frame.index[self.test_frame["id"].astype(str) == dataset_id]
        if len(matches) == 0:
            raise KeyError(dataset_id)
        pos = int(matches[0])
        row = self.test_frame.iloc[pos]
        raw_row_df = self.test_feature_matrix.iloc[[pos]]
        preds = self._predict_row(raw_row_df)
        payload: dict[str, Any] = {
            "dataset_id": str(row["id"]),
            "age": int(row["age"]),
            "sex_code": str(row["sex"]),
            "actual_ad": int(row["ad"]),
            "predicted_ad": preds["residual_mlp"]["predicted_ad"],
            "predicted_ad_probability": preds["residual_mlp"]["ad_probability"],
            "predicted_mmse": preds["residual_mlp"]["predicted_mmse"],
            "models": preds,
            "mmse_ground_truth_available": False,
        }
        if include_shap:
            payload["shap"] = self._explain_row(raw_row_df)
        return payload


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


def _load_frames(include_age_sex: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_frame = _read_dataset(TRAIN_CSV)
    test_frame = _read_dataset(TEST_CSV)
    if list(train_frame.columns) != list(test_frame.columns):
        raise DatasetError("Train and test CSV files must have identical columns in the same order")

    required = {"id", "ad", "mmse", "age", "sex", "CTP_MFCC", "CTP_TF-IDF"}
    if not required.issubset(train_frame.columns):
        raise DatasetError(
            "Both CSV files must include id, ad, mmse, age, sex, CTP_MFCC, and CTP_TF-IDF columns"
        )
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

    X_train_raw = build_feature_matrix(train_frame, include_age_sex=include_age_sex)
    X_test_raw = build_feature_matrix(test_frame, include_age_sex=include_age_sex)

    high_missing_cols = X_train_raw.columns[X_train_raw.isnull().mean() > 0.50].tolist()
    X_train_raw = X_train_raw.drop(columns=high_missing_cols)
    X_test_raw = X_test_raw.drop(columns=high_missing_cols)

    if X_train_raw.shape[1] == 0:
        raise DatasetError("No predictor columns remain after dropping high-missingness columns")

    return train_frame.reset_index(drop=True), test_frame.reset_index(drop=True), X_train_raw, X_test_raw


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
    }


def _roc_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, list[float]]:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "fpr": [round(float(x), 4) for x in fpr],
        "tpr": [round(float(y), 4) for y in tpr],
    }


def _file_fingerprint(include_age_sex: bool) -> str:
    digest = hashlib.sha256()
    contract = {
        "pipeline_version": PIPELINE_VERSION,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__.split("+")[0],
        "xgboost": xgb.__version__,
        "age_sex": include_age_sex,
        "models": ["RandomForestClassifier", "XGBClassifier", "MultiTaskResidualMLP"],
    }
    digest.update(json.dumps(contract, sort_keys=True).encode())
    for path in (TRAIN_CSV, TEST_CSV):
        if not path.is_file():
            raise DatasetError(f"Required dataset file is missing: {path.name}")
        digest.update(path.name.encode())
        with path.open("rb") as dataset_file:
            for block in iter(lambda: dataset_file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def train_and_save_models(epochs: int = 120, lr: float = 1e-3) -> dict[str, Any]:
    _set_seed(RANDOM_STATE)
    device = _select_device()
    app_config = load_config()
    include_age_sex = bool(app_config.get("dataset_model", {}).get("include_age_sex_features", False))
    fingerprint = _file_fingerprint(include_age_sex)

    train_df, test_df, X_train_raw, X_test_raw = _load_frames(include_age_sex)
    y_train_cls = pd.to_numeric(train_df["ad"]).to_numpy(dtype=np.float32)
    y_train_reg = pd.to_numeric(train_df["mmse"], errors="coerce").to_numpy(dtype=np.float32)
    groups_train = train_df["id"].to_numpy()
    y_test_cls = pd.to_numeric(test_df["ad"]).to_numpy(dtype=np.float32)

    valid_mmse_mask = ~np.isnan(y_train_reg)
    if valid_mmse_mask.sum() < 5 or np.any((y_train_reg[valid_mmse_mask] < 0) | (y_train_reg[valid_mmse_mask] > 30)):
        raise DatasetError("Training MMSE labels must include at least five values in the 0-30 range")

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS)
    oof_rf = np.zeros(len(train_df), dtype=np.float64)
    oof_xgb = np.zeros(len(train_df), dtype=np.float64)
    oof_mlp = np.zeros(len(train_df), dtype=np.float64)
    oof_mmse = np.zeros(len(train_df), dtype=np.float64)

    test_rf = np.zeros(len(test_df), dtype=np.float64)
    test_xgb = np.zeros(len(test_df), dtype=np.float64)
    test_mlp = np.zeros(len(test_df), dtype=np.float64)
    test_mmse = np.zeros(len(test_df), dtype=np.float64)

    fold_artifacts: list[dict[str, Any]] = []
    last_fold_shap_context: dict[str, Any] = {}

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_train_raw, y_train_cls, groups_train)):
        prep = ClinicalPreprocessor(corr_threshold=0.85, n_features=25)
        X_tr = prep.fit_transform(X_train_raw.iloc[tr_idx], y_train_cls[tr_idx])
        X_va = prep.transform(X_train_raw.iloc[va_idx])
        X_te = prep.transform(X_test_raw)

        rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE)
        rf.fit(X_tr, y_train_cls[tr_idx])
        oof_rf[va_idx] = rf.predict_proba(X_va)[:, 1]
        test_rf += rf.predict_proba(X_te)[:, 1] / N_SPLITS

        xgb_clf = xgb.XGBClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
        xgb_clf.fit(X_tr, y_train_cls[tr_idx])
        oof_xgb[va_idx] = xgb_clf.predict_proba(X_va)[:, 1]
        test_xgb += xgb_clf.predict_proba(X_te)[:, 1] / N_SPLITS

        mlp = train_residual_mlp(
            X_tr,
            y_train_cls[tr_idx],
            y_train_reg[tr_idx],
            epochs=epochs,
            lr=lr,
            device=device,
        )
        mlp.eval()
        with torch.no_grad():
            va_logits, va_reg = mlp(torch.tensor(X_va, dtype=torch.float32))
            oof_mlp[va_idx] = torch.sigmoid(va_logits).numpy()
            oof_mmse[va_idx] = va_reg.numpy()

            te_logits, te_reg = mlp(torch.tensor(X_te, dtype=torch.float32))
            test_mlp += torch.sigmoid(te_logits).numpy() / N_SPLITS
            test_mmse += te_reg.numpy() / N_SPLITS

        fold_artifacts.append(
            {
                "fold": fold,
                "preprocessor": prep,
                "rf": rf,
                "xgb": xgb_clf,
                "mlp_state_dict": {k: v.cpu() for k, v in mlp.state_dict().items()},
                "mlp_in_features": int(X_tr.shape[1]),
                "mlp_hidden_dim": 64,
                "mlp_dropout": 0.4,
                "X_tr": X_tr,
            }
        )

        if fold == N_SPLITS - 1:
            last_fold_shap_context = {
                "xgb": xgb_clf,
                "X_te": X_te,
                "feature_names": prep.selected_feature_names,
            }

    oof_rmse = float(root_mean_squared_error(y_train_reg[valid_mmse_mask], oof_mmse[valid_mmse_mask]))

    # Global SHAP summary on held-out test set (using last fold XGBoost TreeExplainer, matching notebook)
    global_explainer = shap.TreeExplainer(last_fold_shap_context["xgb"])
    global_shap_matrix = _extract_tree_shap_batch(global_explainer, last_fold_shap_context["X_te"])
    mean_abs_shap = np.mean(np.abs(global_shap_matrix), axis=0)
    global_shap_ranking = sorted(
        [
            {"feature": feat, "mean_abs_shap": float(val)}
            for feat, val in zip(last_fold_shap_context["feature_names"], mean_abs_shap)
        ],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    evaluation: dict[str, Any] = {
        "dataset": "Tencent ASR",
        "architecture": "Dual-Modeling Pipeline (RF & XGBoost Baselines + Multi-Task Residual MLP)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "features_retained_after_missingness": int(X_train_raw.shape[1]),
        "selected_features_per_fold": int(len(last_fold_shap_context["feature_names"])),
        "age_sex_features_enabled": include_age_sex,
        "cv": {
            "folds": N_SPLITS,
            "method": "Speaker-independent StratifiedGroupKFold; in-fold ClinicalPreprocessor (median impute, |r|>0.85 filter, StandardScaler, RFE)",
        },
        "oof_validation": {
            "random_forest": compute_clinical_metrics(y_train_cls, oof_rf),
            "xgboost": compute_clinical_metrics(y_train_cls, oof_xgb),
            "residual_mlp": compute_clinical_metrics(y_train_cls, oof_mlp),
        },
        "test_evaluation": {
            "random_forest": compute_clinical_metrics(y_test_cls, test_rf),
            "xgboost": compute_clinical_metrics(y_test_cls, test_xgb),
            "residual_mlp": compute_clinical_metrics(y_test_cls, test_mlp),
        },
        "roc_curves": {
            "random_forest": _roc_curve_points(y_test_cls, test_rf),
            "xgboost": _roc_curve_points(y_test_cls, test_xgb),
            "residual_mlp": _roc_curve_points(y_test_cls, test_mlp),
        },
        "mmse": {
            "train_rows_with_ground_truth": int(valid_mmse_mask.sum()),
            "oof_rmse": oof_rmse,
            "method": "Multi-Task Residual MLP regression head (masked SmoothL1Loss on 0-30 scale)",
        },
        "global_shap": {
            "explainer": "XGBoost TreeExplainer (last fold on held-out test set)",
            "top_features": global_shap_ranking[:15],
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "fingerprint": fingerprint,
            "kept_columns": list(X_train_raw.columns),
            "folds": fold_artifacts,
        },
        MODEL_ARTIFACT,
    )
    METRICS_FILE.write_text(
        json.dumps({"fingerprint": fingerprint, "evaluation": evaluation}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    global _runtime
    with _runtime_lock:
        _runtime = DatasetRuntime(
            folds=fold_artifacts,
            kept_columns=list(X_train_raw.columns),
            test_frame=test_df,
            test_feature_matrix=X_test_raw,
            metrics=evaluation,
            fingerprint=fingerprint,
        )
    return evaluation


def get_dataset_runtime() -> DatasetRuntime:
    global _runtime
    app_config = load_config()
    include_age_sex = bool(app_config.get("dataset_model", {}).get("include_age_sex_features", False))
    fingerprint = _file_fingerprint(include_age_sex)

    with _runtime_lock:
        if _runtime is not None and _runtime.fingerprint == fingerprint:
            return _runtime

        if not MODEL_ARTIFACT.is_file() or not METRICS_FILE.is_file():
            raise DatasetError(
                "Saved model artifacts or metrics are missing. Run `python -m backend.train_models` after placing the CSV files in data/."
            )
        try:
            bundle = joblib.load(MODEL_ARTIFACT)
            metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, EOFError, json.JSONDecodeError, pickle.UnpicklingError) as error:
            raise DatasetError(f"Could not load the saved dataset model artifacts: {error}") from error

        if not isinstance(bundle, dict) or not {"fingerprint", "kept_columns", "folds"}.issubset(bundle):
            raise DatasetError("Saved model artifact is missing required folds or metadata")
        if not isinstance(metrics, dict) or not isinstance(metrics.get("evaluation"), dict):
            raise DatasetError("Saved metrics file is missing evaluation results")
        if bundle.get("fingerprint") != fingerprint or metrics.get("fingerprint") != fingerprint:
            raise DatasetError(
                "Saved model artifacts do not match the current dataset or configuration. "
                "Run `python -m backend.train_models` to regenerate matching artifacts."
            )

        _, test_df, _, X_test_raw = _load_frames(include_age_sex)
        _runtime = DatasetRuntime(
            folds=bundle["folds"],
            kept_columns=bundle["kept_columns"],
            test_frame=test_df,
            test_feature_matrix=X_test_raw,
            metrics=metrics["evaluation"],
            fingerprint=fingerprint,
        )
        return _runtime
