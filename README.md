# Field Note

A local picture-description workspace with a held-out test-subject MMSE preview and a separate word-count-only research model. Typed descriptions can be submitted to that model for an estimate of the dataset's binary `ad` label. This is not a diagnosis or clinical decision tool; the app does not generate clinical recommendations.

## Install and run

From the project directory:

```powershell
python -m pip install -r requirements.txt
python -m backend.train_text_model
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The frontend requests `/api/...` from the same origin that serves the page. If another older server is already running on that port, stop that specific app process and restart this command so its frontend and API routes are in sync.

Run the tests with:

```powershell
python -m pytest
```

## Available screens

- **New screening:** local session intake, the supplied Cookie Theft image when present, and a text area for the participant's description. The separate research-only model extracts word count and returns its predicted binary `ad` dataset label. The prediction is not saved with the session.
- **Session history:** search, sort, open, and delete locally saved descriptions. Legacy synthetic records are excluded.
- **Dataset preview:** select one of the 48 held-out test rows and see the saved MMSE model's prediction. Test MMSE ground truth is unavailable; the display identifies this as a prediction.
- **Method:** saved evaluation metrics for both separate models, plus the text-feature contract and its limitations.
- **Limitations, Roadmap, Settings:** scope, future work, theme/text/motion preferences, and confirmed local-data deletion.

There is no microphone recording, audio upload, fake sample-case generator, patient-level risk triage, SHAP-style waterfall, clinician acceptance workflow, comparison view, or report export.

## Local API

- `GET /api/health`
- `GET /api/dataset/metrics`
- `GET /api/research/text-metrics`
- `POST /api/research/text-prediction` with `{"description":"..."}`.
- `GET /api/dataset/subjects`
- `GET /api/dataset/subjects/{dataset_id}`
- `POST /api/sessions`
- `GET /api/sessions?q=&sort=newest|oldest`
- `GET /api/sessions/{id}`
- `PUT /api/sessions/{id}/description`
- `DELETE /api/sessions/{id}`
- `DELETE /api/data` requires `{"confirmation":"CLEAR ALL LOCAL DATA"}`.

Interactive API documentation is available at `/docs`.

## Saved model and data requirements

The dataset preview loads the existing `artifacts/dataset_models.joblib` and `artifacts/metrics.json`. It verifies their fingerprint against the local train/test CSVs and current configuration. **The application does not train or overwrite either artifact.** Missing, unreadable, or mismatched artifacts return an explicit service error instead of starting training.

The typed-text baseline is separate: `python -m backend.train_text_model` trains `artifacts/text_research_model.joblib` using only the training CSV and writes held-out evaluation metrics to `artifacts/text_research_metrics.json`. It uses only `CTP_Word Num` to predict the dataset's binary `ad` target, evaluates once on the test CSV, and never trains on test rows. The test split has no MMSE labels, so this model does not predict MMSE. The current 108-row train / 48-row held-out test evaluation is shown in the Method screen.

The app's feature contract counts Unicode letter/number runs as words, keeps internal apostrophes together, and treats hyphens and other punctuation as token boundaries. The training CSV contains only precomputed word counts and no raw transcripts or source tokenizer definition, so exact parity with the original tokenization cannot be verified. Sentence count is also excluded because the source sentence-segmentation rules are undocumented. Pitch, intensity, energy, MFCC, pauses, speech timing/rate, hesitation, POS/parser-derived features, lexical-diversity settings, task-specific discourse annotations, and TF-IDF are not inferred from text and are not inputs to this baseline.

Place the unchanged `Tencent_train_asr.csv` and `Tencent_test_asr.csv` files under `data/`. The saved pipelines use 91 numeric columns after excluding `id`, `ad`, `mmse`, `age`, `sex`, `CTP_MFCC`, and `CTP_TF-IDF`; age/sex remain disabled by default. The trained classifier is for the supplied binary `ad` target, and the regressor is for `mmse`. The UI exposes the held-out MMSE prediction only; it does not display a test MMSE score as ground truth or run test-row classification for a participant.

About-page metrics are loaded from the saved metrics artifact. They are dataset evaluation results, not clinical validation. No test MMSE metric is reported because the test labels are empty.

## Local storage and legacy records

New session records and descriptions are stored in `data/screening.sqlite3` (or `COG_SCREEN_DB`). Session data stays on this device. The clear-data setting also removes legacy recordings from `data/audio` (or `COG_SCREEN_AUDIO`).

Older database rows may contain results from the removed stub workflow. The current API does not expose those result, feature, review, or synthetic fields, and the UI has no routes that display or export them. Existing database rows are not silently deleted; use the confirmed clear-data action if you want to remove all local records.

## Remaining work

- Obtain raw transcripts and documented feature-generation rules to validate text-derived markers beyond the word-count-only research baseline.
- The available dataset models expect precomputed tabular CTP columns; no code here derives those columns from typed descriptions.
- The Cookie Theft image is supplied separately at `assets/cookie_theft.png`; if absent, the page displays an accurate missing-image notice.
