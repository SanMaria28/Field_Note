const app = document.querySelector("#app");
const toast = document.querySelector("#toast");
const MAX_DESCRIPTION_CHARS = 10000;
let datasetSubjectSelection = null;
let toastHandle = null;

const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const score = (value, digits = 1) => Number(value).toFixed(digits);
const stamp = (value) => value ? new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—";
const route = () => location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);

async function api(path, options = {}) {
  const url = new URL(`/api${path}`, window.location.origin);
  const response = await fetch(url, options);
  const type = response.headers.get("content-type") || "";
  const body = type.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = body?.detail || body || response.statusText;
    throw new Error(`${detail} (HTTP ${response.status})`);
  }
  return body;
}

function notify(message) {
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(toastHandle);
  toastHandle = setTimeout(() => toast.classList.remove("visible"), 3200);
}

function formatError(error) {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}

function applyPreferences() {
  const theme = localStorage.getItem("cog-theme") || "light";
  const textSize = localStorage.getItem("cog-text-size") || "normal";
  const reduceMotion = localStorage.getItem("cog-reduce-motion") === "true";
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.setProperty("--body-size", textSize === "large" ? "17px" : "15px");
  document.body.classList.toggle("reduce-motion", reduceMotion);
}

function setNavigation(routeName) {
  document.querySelectorAll(".primary-nav a").forEach((link) => {
    link.classList.toggle("active", link.dataset.route === routeName);
    if (link.dataset.route === routeName) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}

function pageTitle(eyebrow, title, lede = "") {
  return `<p class="eyebrow">${escapeHTML(eyebrow)}</p><h1>${escapeHTML(title)}</h1>${lede ? `<p class="lede">${escapeHTML(lede)}</p>` : ""}`;
}

function waveDivider() {
  return `<svg class="wave-divider" viewBox="0 0 760 28" preserveAspectRatio="none" aria-hidden="true"><path d="M0 14h82l8-6 10 12 10-17 10 17 10-9h84l8-6 9 13 10-17 10 17 9-7h77l9-8 9 15 10-17 9 16 11-7h85l8-5 10 12 10-18 10 18 9-7h92l8-6 10 13 10-16 9 16 10-7h96"></path></svg>`;
}

function renderIntake() {
  setNavigation("screen");
  datasetSubjectSelection = null;
  app.innerHTML = `
    <div class="intro-grid">
      <div>${pageTitle("RESEARCH WORKSPACE / PICTURE DESCRIPTION", "A structured description task", "The participant describes the Cookie Theft picture in their own words. A separate word-count-only research model can estimate the dataset's binary ad label.")}</div>
      <aside class="intro-note"><strong>RESEARCH-ONLY TEXT MODEL</strong>Uses word count only. Its output is not a diagnosis and must not guide care or decisions.</aside>
    </div>
    <section class="dataset-loader" aria-labelledby="dataset-loader-title">
      <div>
        <p class="eyebrow">OPTIONAL / HELD-OUT TEST ROW</p>
        <h3 id="dataset-loader-title">Load subject from dataset</h3>
        <p class="field-hint">Preview the saved MMSE model's prediction for one of the 48 held-out test rows. Test MMSE ground truth is unavailable; this is a model prediction, not a measured score.</p>
      </div>
      <div class="dataset-loader-controls">
        <label class="field"><span class="field-hint">Test subject ID</span><select id="dataset-subject-select" aria-label="Test subject ID"><option value="">Loading test subjects…</option></select></label>
        <button id="load-dataset-subject" class="button secondary small" type="button" disabled>Preview MMSE prediction</button>
      </div>
      <p id="dataset-subject-status" class="field-hint" role="status" aria-live="polite"></p>
    </section>
    <section class="intake-wrap" aria-labelledby="intake-title">
      <div class="section-heading"><div><p class="eyebrow">SESSION INTAKE</p><h2 id="intake-title">Create a local record</h2></div></div>
      <form id="intake-form">
        <div class="form-grid">
          <div class="field"><label for="patient-id">Patient ID or pseudonym</label><input id="patient-id" name="patient_id" required maxlength="80" autocomplete="off" placeholder="e.g. CASE-014"></div>
          <div class="field"><label for="age">Age</label><input id="age" name="age" type="number" min="18" max="120" required inputmode="numeric"></div>
          <div class="field"><label for="sex">Sex</label><select id="sex" name="sex" required><option value="">Select…</option><option>Female</option><option>Male</option><option>Another identity</option><option>Prefer not to say</option></select></div>
          <div class="field"><label for="language">Language spoken</label><input id="language" name="language" required maxlength="80" placeholder="e.g. English"></div>
          <div class="field"><label for="clinician">Clinician name or initials</label><input id="clinician" name="clinician" required maxlength="100" placeholder="No real name required"></div>
          <div class="field full"><label for="notes">Session notes <span class="muted">(optional)</span></label><textarea id="notes" name="notes" maxlength="2000" placeholder="Context relevant to this record"></textarea></div>
        </div>
        <p class="field-hint">The held-out row preview only fills the test subject ID and age. Its opaque sex code is not interpreted or used as a predictor.</p>
        <div class="form-actions"><button class="button accent" type="submit">Continue to picture task <span aria-hidden="true">→</span></button><span id="intake-error" class="record-error" role="alert"></span></div>
      </form>
    </section>
  `;
  document.querySelector("#intake-form").addEventListener("submit", createIntake);
  const datasetSelect = document.querySelector("#dataset-subject-select");
  datasetSelect.addEventListener("change", () => {
    datasetSubjectSelection = null;
    document.querySelector("#dataset-subject-status").textContent = "";
  });
  document.querySelector("#load-dataset-subject").addEventListener("click", loadDatasetSubject);
  loadDatasetSubjectOptions();
}

async function loadDatasetSubjectOptions() {
  const select = document.querySelector("#dataset-subject-select");
  const button = document.querySelector("#load-dataset-subject");
  try {
    const subjects = await api("/dataset/subjects");
    if (!select.isConnected) return;
    select.innerHTML = `<option value="">Choose a held-out test subject…</option>${subjects.map((subject) => `<option value="${escapeHTML(subject.dataset_id)}">TEST-${escapeHTML(subject.dataset_id)}</option>`).join("")}`;
    button.disabled = subjects.length === 0;
  } catch (error) {
    if (!select.isConnected) return;
    select.innerHTML = `<option value="">Test subjects unavailable</option>`;
    document.querySelector("#dataset-subject-status").textContent = `Dataset preview unavailable from ${window.location.origin}: ${formatError(error)}. Confirm this page is served by the current local app.`;
  }
}

async function loadDatasetSubject() {
  const select = document.querySelector("#dataset-subject-select");
  const subjectId = select.value;
  const status = document.querySelector("#dataset-subject-status");
  if (!subjectId) {
    datasetSubjectSelection = null;
    status.textContent = "Choose a held-out test subject first.";
    return;
  }
  datasetSubjectSelection = null;
  status.textContent = "Loading saved-model prediction…";
  try {
    const subject = await api(`/dataset/subjects/${encodeURIComponent(subjectId)}`);
    document.querySelector("#patient-id").value = `TEST-${subject.dataset_id}`;
    document.querySelector("#age").value = subject.age;
    datasetSubjectSelection = subject;
    status.innerHTML = `<span class="dataset-tag">TEST DATASET SUBJECT</span> Predicted MMSE: <strong class="mono">${score(subject.predicted_mmse)}/30</strong> — prediction only; ground truth is unavailable for test rows.`;
  } catch (error) {
    datasetSubjectSelection = null;
    status.textContent = `Could not load test subject: ${formatError(error)}`;
  }
}

async function createIntake(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const error = document.querySelector("#intake-error");
  error.textContent = "";
  const values = Object.fromEntries(new FormData(form));
  values.age = Number(values.age);
  if (datasetSubjectSelection) {
    const datasetNote = `Held-out test dataset row ${datasetSubjectSelection.dataset_id}; saved model predicted MMSE ${score(datasetSubjectSelection.predicted_mmse)}/30; test MMSE ground truth unavailable.`;
    if (values.notes.length + datasetNote.length + 1 > 2000) {
      error.textContent = "Shorten session notes to make room for the dataset prediction record.";
      return;
    }
    values.notes = [values.notes, datasetNote].filter(Boolean).join("\n");
  }
  try {
    const session = await api("/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(values),
    });
    location.hash = `#/session/${encodeURIComponent(session.id)}/edit`;
  } catch (failure) {
    error.textContent = formatError(failure);
  }
}

function pictureMarkup() {
  return `<div class="prompt-image">
    <img src="/assets/cookie_theft.png" alt="Cookie Theft picture prompt" id="prompt-image">
    <div class="image-placeholder" id="image-placeholder" hidden><strong>PICTURE NOT AVAILABLE</strong>Place the supplied file at<br><code>/assets/cookie_theft.png</code></div>
  </div>`;
}

function watchPromptImage() {
  const image = document.querySelector("#prompt-image");
  image.addEventListener("error", () => {
    image.hidden = true;
    document.querySelector("#image-placeholder").hidden = false;
  });
}

async function renderDescriptionEditor(sessionId) {
  setNavigation("screen");
  app.innerHTML = `<p class="loading">Loading local session…</p>`;
  let session;
  try {
    session = await api(`/sessions/${encodeURIComponent(sessionId)}`);
  } catch (error) {
    app.innerHTML = `<div class="error-panel">Session could not be loaded: ${escapeHTML(formatError(error))}</div><a class="button secondary" href="#/screen">Return to intake</a>`;
    return;
  }
  app.innerHTML = `
    <div class="flow-head">
      <div><p class="eyebrow">PICTURE DESCRIPTION / LOCAL RECORD</p><h1>${escapeHTML(session.patient_id)}</h1><p class="lede">Please tell me everything you see happening in this picture. Type the participant's description below.</p></div>
      <span class="field-hint">${escapeHTML(stamp(session.created_at))}</span>
    </div>
    <div class="prompt-layout">
      <div>
        ${pictureMarkup()}
        <p class="field-hint">Prompt image: Cookie Theft scene. Supplied locally by the project owner.</p>
      </div>
      <section class="instructions">
        <h3>Instructions for the participant</h3>
        <p>“Please tell me everything you see happening in this picture.”</p>
        <p>Allow the participant to describe the scene in their own words. Avoid interrupting or supplying details.</p>
        <div class="notice">The description is stored locally. A separate research-only model can use its word count to predict the dataset target label “ad”; no acoustic measurements or other linguistic annotations are inferred. This is not a diagnosis or clinical decision tool.</div>
      </section>
    </div>
    <div class="field full" style="margin-top:24px">
      <label for="picture-description">Participant's picture description</label>
      <textarea id="picture-description" maxlength="${MAX_DESCRIPTION_CHARS}" rows="10" placeholder="Type the participant's description here…">${escapeHTML(session.description)}</textarea>
      <span class="field-hint"><span id="description-count">${session.description.length}</span> / ${MAX_DESCRIPTION_CHARS} characters</span>
    </div>
    <p id="description-status" class="field-hint" role="status" aria-live="polite"></p>
    <p id="description-error" class="record-error" role="alert"></p>
    <p id="text-prediction-status" class="field-hint" role="status" aria-live="polite"></p>
    <p id="text-prediction-error" class="record-error" role="alert"></p>
    <div id="text-prediction-result" class="notice" role="status" aria-live="polite" hidden></div>
    <div class="button-row" style="margin-top:18px">
      <button class="button accent" id="save-description" type="button">Save description locally</button>
      <button class="button secondary" id="predict-description" type="button">Run research-only estimate</button>
      <a class="button secondary" href="#/sessions">Session history</a>
    </div>`;
  watchPromptImage();
  const textarea = document.querySelector("#picture-description");
  textarea.addEventListener("input", () => {
    document.querySelector("#description-count").textContent = String(textarea.value.length);
    document.querySelector("#text-prediction-status").textContent = "";
    document.querySelector("#text-prediction-error").textContent = "";
    document.querySelector("#text-prediction-result").hidden = true;
  });
  document.querySelector("#save-description").addEventListener("click", () => saveDescription(sessionId));
  document.querySelector("#predict-description").addEventListener("click", runTextPrediction);
}

async function runTextPrediction() {
  const textarea = document.querySelector("#picture-description");
  const button = document.querySelector("#predict-description");
  const status = document.querySelector("#text-prediction-status");
  const error = document.querySelector("#text-prediction-error");
  const result = document.querySelector("#text-prediction-result");
  error.textContent = "";
  result.hidden = true;
  button.disabled = true;
  status.textContent = "Running the word-count-only research model…";
  try {
    const prediction = await api("/research/text-prediction", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description: textarea.value }),
    });
    result.textContent = `Research-only dataset target “${prediction.target}” predicted class ${prediction.predicted_label}. Extracted word count: ${prediction.features["CTP_Word Num"]}. This is not a diagnosis or clinical decision.`;
    result.hidden = false;
    status.textContent = "Prediction generated from the current text; it has not been saved.";
  } catch (failure) {
    status.textContent = "";
    error.textContent = `Could not generate the research-only estimate: ${formatError(failure)}`;
  } finally {
    button.disabled = false;
  }
}

async function saveDescription(sessionId) {
  const textarea = document.querySelector("#picture-description");
  const error = document.querySelector("#description-error");
  const status = document.querySelector("#description-status");
  const button = document.querySelector("#save-description");
  error.textContent = "";
  status.textContent = "";
  button.disabled = true;
  try {
    const session = await api(`/sessions/${encodeURIComponent(sessionId)}/description`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description: textarea.value }),
    });
    textarea.value = session.description;
    document.querySelector("#description-count").textContent = String(session.description.length);
    status.textContent = "Description saved on this device. No model inference was run.";
  } catch (failure) {
    error.textContent = formatError(failure);
  } finally {
    button.disabled = false;
  }
}

async function renderSession(sessionId) {
  setNavigation("sessions");
  app.innerHTML = `<p class="loading">Loading local session…</p>`;
  try {
    const session = await api(`/sessions/${encodeURIComponent(sessionId)}`);
    app.innerHTML = `
      <div class="result-top">
        <div>${pageTitle("LOCAL SESSION RECORD", session.patient_id, `${stamp(session.created_at)} · ${session.age} years · ${session.language} · Clinician ${session.clinician}`)}</div>
        <div class="button-row"><a class="button secondary small" href="#/sessions">← History</a><a class="button accent small" href="#/session/${encodeURIComponent(session.id)}/edit">Edit description</a></div>
      </div>
      <div class="session-detail-print"><p><strong>Sex:</strong> ${escapeHTML(session.sex)} &nbsp; <strong>Notes:</strong> ${escapeHTML(session.notes || "—")}</p></div>
      <hr class="rule">
      <p class="eyebrow">PARTICIPANT DESCRIPTION</p>
      <div class="description-record">${session.description ? escapeHTML(session.description).replace(/\n/g, "<br>") : `<p class="muted">No description has been saved for this session.</p>`}</div>
      <p class="field-hint">The description is stored locally; research-only model outputs are not saved with this record.</p>`;
  } catch (error) {
    app.innerHTML = `<div class="error-panel">Session could not be loaded: ${escapeHTML(formatError(error))}</div><a class="button secondary" href="#/sessions">Return to history</a>`;
  }
}

async function renderHistory(search = "", sort = "newest") {
  setNavigation("sessions");
  app.innerHTML = `<p class="loading">Loading local records…</p>`;
  try {
    const sessions = await api(`/sessions?q=${encodeURIComponent(search)}&sort=${encodeURIComponent(sort)}`);
    const records = sessions.length ? `
      <div class="table-wrap"><table class="session-table"><thead><tr><th>Participant / ID</th><th>Date</th><th>Language</th><th>Description</th><th>Actions</th></tr></thead><tbody>
      ${sessions.map((session) => `<tr>
        <td><span class="session-patient">${escapeHTML(session.patient_id)}</span><br><span class="field-hint">${escapeHTML(session.clinician)}</span></td>
        <td class="mono">${escapeHTML(stamp(session.created_at))}</td>
        <td>${escapeHTML(session.language)}</td>
        <td>${session.description ? `${escapeHTML(session.description.slice(0, 100))}${session.description.length > 100 ? "…" : ""}` : `<span class="muted">Not saved</span>`}</td>
        <td><div class="session-actions"><a class="button secondary small" href="#/session/${encodeURIComponent(session.id)}">Open</a><button class="button danger small" data-delete="${escapeHTML(session.id)}" type="button">Delete</button></div></td>
      </tr>`).join("")}
      </tbody></table></div>` : `<div class="empty-state"><h3>No local records</h3><p>Saved participant descriptions appear here. Research-only model outputs are not stored with records.</p><a class="button accent" href="#/screen">Create a record</a></div>`;
    app.innerHTML = `${pageTitle("LOCAL RECORDS", "Session history", "Search saved picture-description records. Descriptions remain on this device.")}<div class="toolbar"><input id="history-search" class="toolbar-input" type="search" value="${escapeHTML(search)}" placeholder="Search ID, clinician, notes, or description" aria-label="Search sessions"><label for="history-sort" class="field-hint">Sort by</label><select id="history-sort" aria-label="Sort sessions"><option value="newest" ${sort === "newest" ? "selected" : ""}>Newest first</option><option value="oldest" ${sort === "oldest" ? "selected" : ""}>Oldest first</option></select></div>${records}<p id="history-error" class="record-error" role="alert"></p>`;
    const searchInput = document.querySelector("#history-search");
    let searchDelay;
    searchInput.addEventListener("input", () => {
      clearTimeout(searchDelay);
      searchDelay = setTimeout(() => renderHistory(searchInput.value, document.querySelector("#history-sort").value), 220);
    });
    document.querySelector("#history-sort").addEventListener("change", (event) => renderHistory(searchInput.value, event.target.value));
    document.querySelectorAll("[data-delete]").forEach((button) => button.addEventListener("click", async () => {
      if (!confirm("Delete this local session and its saved description? This cannot be undone.")) return;
      try {
        await api(`/sessions/${encodeURIComponent(button.dataset.delete)}`, { method: "DELETE" });
        notify("Local session deleted.");
        renderHistory(searchInput.value, document.querySelector("#history-sort").value);
      } catch (error) {
        document.querySelector("#history-error").textContent = formatError(error);
      }
    }));
  } catch (error) {
    app.innerHTML = `<div class="error-panel">Session history could not be loaded: ${escapeHTML(formatError(error))}</div>`;
  }
}

function metricRow(title, values) {
  return `<section class="metrics-block"><h3>${escapeHTML(title)}</h3><div class="metric-values">${Object.entries(values).map(([label, value]) => `<div><span class="score-label">${escapeHTML(label)}</span><strong class="metric-number mono">${(Number(value) * 100).toFixed(1)}%</strong></div>`).join("")}</div></section>`;
}

function renderAbout() {
  setNavigation("about");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / METHOD", "Dataset models and text intake", "The supplied tabular models remain separate from a word-count-only research baseline that accepts the typed picture description.")}
    <section class="dataset-metrics" aria-labelledby="dataset-metrics-title">
      <p class="eyebrow">SAVED MODEL EVALUATION</p>
      <h2 id="dataset-metrics-title">Evaluation metrics</h2>
      <p class="field-hint">These are dataset evaluation results, not clinical validation. Classification test metrics use the held-out test labels once. MMSE metrics use training rows only; test MMSE labels are missing. This application loads the saved artifacts and does not train or overwrite them.</p>
      <div id="dataset-metrics-content" class="loading" role="status" aria-live="polite">Loading saved evaluation metrics…</div>
    </section>
    <section class="dataset-metrics" aria-labelledby="text-model-metrics-title">
      <p class="eyebrow">RESEARCH-ONLY TEXT BASELINE</p>
      <h2 id="text-model-metrics-title">Word-count model evaluation</h2>
      <p class="field-hint">Evaluated on the held-out test split without training on it. This small-sample result is not clinical validation; the CSV does not document its original word tokenizer.</p>
      <div id="text-model-metrics-content" class="loading" role="status" aria-live="polite">Loading text-model evaluation…</div>
    </section>
    <hr class="rule">
    <div class="info-row"><span class="info-index">01</span><div><h3>Picture-description input</h3><p>The research baseline extracts only a reproducible word count from the typed description and predicts the dataset's binary <code>ad</code> label. It does not display a confidence score, and the result is not saved with the session.</p></div></div>
    <div class="info-row"><span class="info-index">02</span><div><h3>Tabular dataset models</h3><p>The saved classifier and MMSE regressor use precomputed numeric columns from the supplied CSV files. The held-out test-subject preview uses the saved MMSE model; its test ground truth is unavailable.</p></div></div>
    <div class="info-row"><span class="info-index">03</span><div><h3>Inference boundary</h3><p>Pitch, energy, pauses, speech rate, MFCC, POS/parser-derived measures, sentence counts, discourse annotations, and TF-IDF cannot be reproduced from the supplied typed text and files. They are excluded. The word-count tokenizer is defined by this app but cannot be checked against the undocumented source tokenizer.</p></div></div>
  </article>`;
  loadAboutMetrics();
  loadTextModelMetrics();
}

async function loadTextModelMetrics() {
  const target = document.querySelector("#text-model-metrics-content");
  try {
    const metrics = await api("/research/text-metrics");
    if (!target.isConnected) return;
    const evaluation = metrics.held_out_test_evaluation;
    target.classList.remove("loading");
    target.innerHTML = `
      <p class="field-hint">${metrics.training_rows} training rows · ${metrics.held_out_test_rows} held-out test rows · feature: ${escapeHTML(metrics.feature_columns.join(", "))}</p>
      ${metricRow("Held-out test · evaluated once", { accuracy: evaluation.accuracy, F1: evaluation.f1, AUC: evaluation.auc })}
    `;
  } catch (error) {
    if (!target.isConnected) return;
    target.className = "error-panel";
    target.textContent = `Research text-model metrics unavailable: ${formatError(error)}`;
  }
}

async function loadAboutMetrics() {
  const target = document.querySelector("#dataset-metrics-content");
  try {
    const metrics = await api("/dataset/metrics");
    if (!target.isConnected) return;
    const cv = metrics.classification.train_cross_validation;
    const test = metrics.classification.test_evaluation;
    const mmse = metrics.mmse.cross_validation;
    target.classList.remove("loading");
    target.innerHTML = `
      <p class="field-hint">${escapeHTML(metrics.dataset)} · ${metrics.train_rows} train rows · ${metrics.test_rows} held-out test rows · ${metrics.features_used} features · age/sex features ${metrics.age_sex_features_enabled ? "enabled by config" : "excluded by config"}</p>
      ${metricRow(`Classification · train-only nested ${cv.folds}-fold cross-validation`, { accuracy: cv.accuracy, F1: cv.f1, AUC: cv.auc })}
      ${metricRow("Classification · held-out test CSV (evaluated once)", { accuracy: test.accuracy, F1: test.f1, AUC: test.auc })}
      <section class="metrics-block"><h3>MMSE · train-only ${mmse.folds}-fold cross-validation · ${metrics.mmse.train_rows_with_ground_truth} labeled train rows</h3><div class="metric-values"><div><span class="score-label">RMSE / 30-point scale</span><strong class="metric-number mono">${score(mmse.rmse, 2)}</strong></div></div></section>
    `;
  } catch (error) {
    if (!target.isConnected) return;
    target.className = "error-panel";
    target.textContent = `Saved dataset evaluation metrics could not be loaded: ${formatError(error)}`;
  }
}

function renderLimitations() {
  setNavigation("limitations");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / LIMITATIONS", "Scope and limitations", "The following constraints should guide interpretation and future work.")}
    <hr class="rule">
    <div class="info-row"><span class="info-index">MODEL</span><div><h3>Word-count-only research estimate</h3><p>The typed description is passed to a separate research model that uses only a locally extracted word count to estimate the dataset's binary <code>ad</code> label. The prediction is not a diagnosis or for clinical decisions.</p></div></div>
    <div class="info-row"><span class="info-index">DATA</span><div><h3>Limited dataset context</h3><p>The supplied train/test tables are small. Their evaluation metrics do not establish clinical validity or generalization to other populations or settings.</p></div></div>
    <div class="info-row"><span class="info-index">USE</span><div><h3>Not a diagnostic tool</h3><p>The held-out MMSE value is a model prediction with no test ground truth. Final medical decisions stay with the clinician.</p></div></div>
    <div class="info-row"><span class="info-index">LOCAL</span><div><h3>Data handling</h3><p>Session records and descriptions are stored locally. Use pseudonyms and avoid entering identifying patient details in this prototype.</p></div></div>
  </article>`;
}

function renderRoadmap() {
  setNavigation("roadmap");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / ROADMAP", "Development sequence", "Future work depends on a documented feature schema and appropriate validation.")}
    <hr class="rule">
    <div class="info-row"><span class="info-index">NOW</span><div><h3>Word-count baseline</h3><p>A separate research-only model predicts the dataset's binary <code>ad</code> label from one typed-text feature: word count.</p></div></div>
    <div class="info-row"><span class="info-index">NEXT</span><div><h3>Validate richer text features</h3><p>Raw transcripts and documented feature definitions are needed to reproduce POS, syntax, lexical-diversity, and discourse markers reliably. No acoustic feature can be inferred from typed text.</p></div></div>
    <div class="info-row"><span class="info-index">LATER</span><div><h3>Additional modalities</h3><p>Consider other inputs only after their processing, model contract, and validation are defined.</p></div></div>
  </article>`;
}

function renderSettings() {
  setNavigation("settings");
  const theme = localStorage.getItem("cog-theme") || "light";
  const textSize = localStorage.getItem("cog-text-size") || "normal";
  const reduceMotion = localStorage.getItem("cog-reduce-motion") === "true";
  app.innerHTML = `${pageTitle("PREFERENCES / THIS DEVICE", "Settings", "Presentation preferences and local data controls.")}<section class="settings-section"><div><h3>Appearance</h3><p>Switch between the paper and dark editorial palettes.</p></div><select id="setting-theme" aria-label="Color theme"><option value="light" ${theme === "light" ? "selected" : ""}>Light</option><option value="dark" ${theme === "dark" ? "selected" : ""}>Dark</option></select></section>
    <section class="settings-section"><div><h3>Text size</h3><p>Increase body text for comfortable reading.</p></div><select id="setting-text-size" aria-label="Text size"><option value="normal" ${textSize === "normal" ? "selected" : ""}>Standard</option><option value="large" ${textSize === "large" ? "selected" : ""}>Large</option></select></section>
    <section class="settings-section"><div><h3>Motion</h3><p>Limit transitions and animation.</p></div><label class="check-control"><input id="setting-motion" type="checkbox" ${reduceMotion ? "checked" : ""}> Reduce motion</label></section>
    <section class="settings-section"><div><h3>Clear local data</h3><p>Delete saved sessions, descriptions, and legacy local recordings from this device. This cannot be undone.</p></div><button id="clear-data" class="button danger" type="button">Clear all local data</button></section>
    <p id="settings-error" class="record-error" role="alert"></p>`;
  document.querySelector("#setting-theme").addEventListener("change", (event) => {
    localStorage.setItem("cog-theme", event.target.value);
    applyPreferences();
  });
  document.querySelector("#setting-text-size").addEventListener("change", (event) => {
    localStorage.setItem("cog-text-size", event.target.value);
    applyPreferences();
  });
  document.querySelector("#setting-motion").addEventListener("change", (event) => {
    localStorage.setItem("cog-reduce-motion", String(event.target.checked));
    applyPreferences();
  });
  document.querySelector("#clear-data").addEventListener("click", clearLocalData);
}

async function clearLocalData() {
  if (!confirm("Permanently delete all local sessions, descriptions, and legacy recordings?")) return;
  const phrase = prompt('Type "CLEAR ALL LOCAL DATA" to confirm.');
  if (phrase === null) return;
  try {
    const result = await api("/data", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirmation: phrase }),
    });
    notify(`${result.sessions_deleted} local session(s) cleared.`);
    location.hash = "#/settings";
    renderSettings();
  } catch (error) {
    document.querySelector("#settings-error").textContent = formatError(error);
  }
}

function renderNotFound() {
  setNavigation("");
  app.innerHTML = `<div class="not-found"><div><p class="eyebrow">404 / NOT FOUND</p><strong>∅</strong><h2>This page is not in the record.</h2><p class="muted">The route may have changed or no longer exists.</p><a class="button secondary" href="#/screen">Return to screening</a></div></div>`;
}

function renderRoute() {
  applyPreferences();
  const parts = route();
  const name = parts[0] || "screen";
  if (name === "screen" && parts.length <= 1) renderIntake();
  else if (name === "sessions" && parts.length === 1) renderHistory();
  else if (name === "session" && parts.length === 2) renderSession(parts[1]);
  else if (name === "session" && parts.length === 3 && parts[2] === "edit") renderDescriptionEditor(parts[1]);
  else if (name === "about" && parts.length === 1) renderAbout();
  else if (name === "limitations" && parts.length === 1) renderLimitations();
  else if (name === "roadmap" && parts.length === 1) renderRoadmap();
  else if (name === "settings" && parts.length === 1) renderSettings();
  else renderNotFound();
  app.focus({ preventScroll: true });
}

document.querySelector("#theme-quick").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("cog-theme", next);
  applyPreferences();
});

window.addEventListener("hashchange", renderRoute);
applyPreferences();
renderRoute();
