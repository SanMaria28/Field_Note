# Non-Invasive Cognitive Screening Using Acoustic and Linguistic Biomarkers

A locally run clinician-facing decision-support prototype for an early Alzheimer's screening workflow. The app is designed for synthetic demonstrations and pseudonymous records. It is not a diagnostic tool, and its model and feature outputs are placeholders.

## Install and run

From the project directory, install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the local app:

```powershell
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. To run the tests:

```powershell
python -m pytest
```

All session records, audio files, and audit entries are stored locally under `data/`. The interface does not send session data to an external service. Fonts are requested from Google Fonts; system fallbacks are provided if they are unavailable.

## Screens

- **New screening:** pseudonymous intake, Cookie Theft picture prompt, two-minute microphone recording with pause/resume/stop/re-record and playback, placeholder biomarker panel, risk triage, and clinician review.
- **Session history:** search and sort saved sessions, open, delete, export, and select two sessions to compare. Synthetic examples are labeled wherever shown.
- **Compare:** side-by-side scores, restricted to sessions with the same patient ID.
- **Printable report:** patient/session details, scores, waterfall, clinician decision and audit, demo badge when the stub is active, and disclaimer. Use **Print / Save as PDF** in the browser print dialog.
- **Settings:** light/dark palette, text size, reduced motion, and confirmed local-data deletion.
- **Method, Limitations, Roadmap:** project pipeline summary, known dataset/tool limitations, and the specified development sequence.
- **404:** designed not-found state for unsupported routes.

## API

- `GET /api/health`, `GET /api/config`
- `POST /api/sessions`, `GET /api/sessions`, `GET /api/sessions/{id}`, `DELETE /api/sessions/{id}`
- `PUT /api/sessions/{id}/audio` accepts the raw audio request body; maximum 25 MB.
- `POST /api/sessions/{id}/analyze`
- `POST /api/samples`
- `POST /api/sessions/{id}/review`
- `GET /api/compare?first={id}&second={id}`
- `GET /api/sessions/{id}/report`
- `DELETE /api/data` requires the confirmation phrase `CLEAR ALL LOCAL DATA`.

Interactive API documentation is available at `/docs`.

## What is and is not implemented

- `config.json` selects the backend with the single setting `"MODEL_BACKEND": "stub"`. It also contains clearly labeled placeholder risk thresholds; these thresholds are not validated.
- `StubModel` returns deterministic demonstration scores and contributions. Contributions sum to the probability output. The visible DEMO MODE badge is shown whenever this backend is active.
- `extract_features(audio_path)` intentionally returns fixed illustrative values. No feature extraction, speech-to-text, audio signal processing, or trained inference occurs.
- `RealModel` is an empty adapter with a deliberate not-implemented response. Selecting it does not pretend a model is present.
- Risk bands are descriptive placeholder categories only. No accuracy, clinical validity, or medical outcome is claimed.
- Sample cases are synthetic; their patient IDs begin with `SYNTH-` and their notes explicitly identify them as synthetic.
- The Cookie Theft prompt image is not included. Supply it as `assets/cookie_theft.png`; until then, the interface displays a clear placeholder.
- SQLite is created automatically at `data/screening.sqlite3`. Audio is stored in `data/audio/`. To keep all data out of the project directory, set `COG_SCREEN_DB` and `COG_SCREEN_AUDIO` to local paths before starting the server.

## Assumptions and future model/data integration

1. The real model and dataset are not available in this prototype. The five feature labels used by the stub are the labels specified for the demonstration; no values are claimed to be measured or clinically meaningful.
2. The clinician supplies a session ID/pseudonym, age (18–120), sex, language, and clinician name or initials. The app does not require a patient's real name.
3. Browser microphone permission and a recording-capable browser are required for real session audio capture. Synthetic sessions can be reviewed without a microphone.
4. Placeholder risk bands use the configurable `low_max` and `moderate_max` values in `config.json`; neither values nor resulting bands are clinical thresholds.
5. To integrate the future model: place the trained artifact and its versioned feature schema in a local model directory; implement loading and inference in `backend/models/real_model.py`; return the `predict(features)` contract (`risk_probability`, `mmse`, `base_value`, `contributions`); ensure contributions sum to the probability and scores respect their ranges; implement real extraction in `backend/features.py` using the agreed dataset schema; update the backend selector in `config.json` to `"MODEL_BACKEND": "real"`; and add tests using representative fixtures before using any real data. The real adapter currently raises an explicit not-implemented error.
6. To add the dataset later, document its source, consent and access conditions, schema, preprocessing, split strategy, and validation separately. Do not copy real data into this prototype by default.
7. ADReSS is a small English-language cohort (~156 subjects) describing a Western 1970s kitchen scene, so it may not generalize to non-English speakers. Hand-crafted features miss fine-grained temporal rhythm in raw audio. The tool supports screening only; final medical decisions stay with the clinician.

## Project layout

```text
backend/
  api.py
  config.py
  db.py
  features.py
  models/
    adapter.py
    stub_model.py
    real_model.py
  tests/
frontend/
  index.html
  styles.css
  app.js
assets/
config.json
requirements.txt
```
