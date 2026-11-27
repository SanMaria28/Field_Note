# Field Note

A local picture-description workspace integrated with a **Dual-Modeling Pipeline** (Random Forest & XGBoost baselines vs. a PyTorch **Multi-Task Residual MLP**) and **per-test-case SHAP explainability** on the Tencent ASR dataset. This is a research prototype, not a diagnosis or clinical decision tool.

## Install and run

From the project directory:

```powershell
python -m pip install -r requirements.txt
python -m backend.train_models
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Run the test suite with:

```powershell
python -m pytest
```

## Architecture

1. **Feature Extraction & Cleaning** (`backend/dataset_models.py`):
   - Parses stringified `CTP_MFCC` and `CTP_TF-IDF` array columns into `mean`, `std`, and `max` summary statistics.
   - Excludes identifiers (`id`), labels (`ad`, `mmse`), raw arrays, and demographics (`age`, `sex` unless enabled in `config.json`).
   - Drops columns with `>50%` missingness based strictly on the training split.
2. **Leakage-Free In-Fold `ClinicalPreprocessor`**:
   - Fits strictly inside each of the 5 speaker-independent `StratifiedGroupKFold` splits: median imputation, zero-variance pruning, Pearson multicollinearity filtering (`|r| > 0.85`), `StandardScaler`, and Recursive Feature Elimination (`RFE` with a 100-tree `RandomForestClassifier`, selecting up to 25 features).
3. **Dual-Modeling Pipeline**:
   - **Random Forest Baseline**: `RandomForestClassifier(n_estimators=200, max_depth=6)`
   - **XGBoost Baseline**: `XGBClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8)`
   - **Multi-Task Residual MLP (PyTorch)**: `ResidualBlock` (`Linear -> BatchNorm1d -> GELU -> Dropout(0.4) -> Linear -> BatchNorm1d` + skip connection) with dual heads for binary `ad` logits (`BCEWithLogitsLoss`) and continuous `mmse` on `[0, 30]` (`SmoothL1Loss`, masking missing training MMSE labels).
4. **Global & Per-Test-Case SHAP**:
   - **Per-Test-Case SHAP**: Running any held-out test subject returns predictions from all 3 models alongside local SHAP attributions (`XGBoost TreeExplainer`, `Residual MLP AD KernelExplainer`, and `Residual MLP MMSE KernelExplainer`), rendered in the UI as an interactive waterfall chart and biomarker table.
   - **Global SHAP**: `TreeExplainer` mean `|SHAP|` feature rankings on the held-out test split, shown on the Method & Metrics screen.

## Data requirements

Place `Tencent_train_asr.csv` and `Tencent_test_asr.csv` under `data/` and run `python -m backend.train_models` to generate `artifacts/dataset_models.joblib` and `artifacts/metrics.json`.

## Local API

- `GET /api/health`
- `GET /api/dataset/subjects`
- `GET /api/dataset/subjects/{dataset_id}?include_shap=true`
- `GET /api/dataset/metrics`
- `POST /api/sessions`
- `GET /api/sessions?q=&sort=newest|oldest`
- `GET /api/sessions/{id}`
- `PUT /api/sessions/{id}/description`
- `DELETE /api/sessions/{id}`
- `DELETE /api/data` (requires `{"confirmation":"CLEAR ALL LOCAL DATA"}`)

Interactive API documentation is available at `/docs`.
