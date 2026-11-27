const app = document.querySelector("#app");
const toast = document.querySelector("#toast");
const MAX_DESCRIPTION_CHARS = 10000;
let datasetSubjectSelection = null;
let activeShapKey = "mlp_ad";
let toastHandle = null;

const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const score = (value, digits = 1) => Number(value).toFixed(digits);
const pct = (value, digits = 1) => `${(Number(value) * 100).toFixed(digits)}%`;
const signed = (value, digits = 3) => {
  const num = Number(value);
  return `${num >= 0 ? "+" : ""}${num.toFixed(digits)}`;
};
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

function renderIntake() {
  setNavigation("screen");
  datasetSubjectSelection = null;
  app.innerHTML = `
    <div class="intro-grid">
      <div>${pageTitle("RESEARCH WORKSPACE / DUAL-MODELING + SHAP", "Test-case runner & screening intake", "Run a held-out Tencent ASR test subject through the 5-fold ensemble (Random Forest, XGBoost, and Multi-Task Residual MLP) with per-case SHAP attribution, or create a local Cookie Theft record.")}</div>
      <aside class="intro-note"><strong>DUAL-MODELING ARCHITECTURE</strong>Combines classical baselines (RF &amp; XGBoost) with a PyTorch Multi-Task Residual MLP (AD + MMSE) and SHAP explainability. Research prototype only — not a diagnosis.</aside>
    </div>
    <section class="dataset-loader" aria-labelledby="dataset-loader-title">
      <div>
        <p class="eyebrow">HELD-OUT TEST CASE RUNNER (n=48)</p>
        <h3 id="dataset-loader-title">Run subject &amp; view SHAP</h3>
        <p class="field-hint">Runs the 5-fold ensemble on one held-out test row, compares AD &amp; MMSE predictions across models, and computes local SHAP biomarker attributions for that subject.</p>
      </div>
      <div class="dataset-loader-controls">
        <label class="field"><span class="field-hint">Test subject ID</span><select id="dataset-subject-select" aria-label="Test subject ID"><option value="">Loading test subjects…</option></select></label>
        <button id="load-dataset-subject" class="button accent small" type="button" disabled>Run test case &amp; SHAP</button>
      </div>
      <p id="dataset-subject-status" class="field-hint" role="status" aria-live="polite"></p>
      <div id="dataset-run-panel" class="test-run-panel" hidden></div>
    </section>
    <section class="intake-wrap" aria-labelledby="intake-title">
      <div class="section-heading"><div><p class="eyebrow">LOCAL SESSION INTAKE</p><h2 id="intake-title">Create a local record</h2></div></div>
      <form id="intake-form">
        <div class="form-grid">
          <div class="field"><label for="patient-id">Patient ID or pseudonym</label><input id="patient-id" name="patient_id" required maxlength="80" autocomplete="off" placeholder="e.g. CASE-014"></div>
          <div class="field"><label for="age">Age</label><input id="age" name="age" type="number" min="18" max="120" required inputmode="numeric"></div>
          <div class="field"><label for="sex">Sex</label><select id="sex" name="sex" required><option value="">Select…</option><option>Female</option><option>Male</option><option>Another identity</option><option>Prefer not to say</option></select></div>
          <div class="field"><label for="language">Language spoken</label><input id="language" name="language" required maxlength="80" placeholder="e.g. English"></div>
          <div class="field"><label for="clinician">Clinician name or initials</label><input id="clinician" name="clinician" required maxlength="100" placeholder="No real name required"></div>
          <div class="field full"><label for="notes">Session notes <span class="muted">(optional)</span></label><textarea id="notes" name="notes" maxlength="2000" placeholder="Context relevant to this record"></textarea></div>
        </div>
        <p class="field-hint">Running a held-out test row pre-fills the test subject ID and age. Sex/age are excluded from the default predictor pipeline.</p>
        <div class="form-actions"><button class="button accent" type="submit">Continue to picture task <span aria-hidden="true">→</span></button><span id="intake-error" class="record-error" role="alert"></span></div>
      </form>
    </section>
  `;
  document.querySelector("#intake-form").addEventListener("submit", createIntake);
  const datasetSelect = document.querySelector("#dataset-subject-select");
  datasetSelect.addEventListener("change", () => {
    datasetSubjectSelection = null;
    document.querySelector("#dataset-subject-status").textContent = "";
    const panel = document.querySelector("#dataset-run-panel");
    panel.hidden = true;
    panel.innerHTML = "";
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
    select.innerHTML = `<option value="">Choose a held-out test subject…</option>${subjects.map((subject) => `<option value="${escapeHTML(subject.dataset_id)}">TEST-${escapeHTML(subject.dataset_id)} (AD prob ${pct(subject.predicted_ad_probability, 0)})</option>`).join("")}`;
    button.disabled = subjects.length === 0;
  } catch (error) {
    if (!select.isConnected) return;
    select.innerHTML = `<option value="">Test subjects unavailable</option>`;
    document.querySelector("#dataset-subject-status").textContent = `Test runner unavailable from ${window.location.origin}: ${formatError(error)}.`;
  }
}

function buildWaterfallSVG(explanation) {
  const top = explanation.contributions.slice(0, 10);
  if (!top.length) {
    return `<p class="muted">No SHAP contributions available.</p>`;
  }
  const restSum = explanation.contributions.slice(10).reduce((acc, item) => acc + item.shap_value, 0);
  const steps = top.map((item) => ({ label: item.feature, delta: item.shap_value }));
  if (explanation.contributions.length > 10) {
    steps.push({ label: `${explanation.contributions.length - 10} other features`, delta: restSum });
  }

  // Compute cumulative bounds
  let running = explanation.base_value;
  const bars = [];
  const points = [running];
  for (const step of steps) {
    const start = running;
    const end = running + step.delta;
    bars.push({ label: step.label, delta: step.delta, start, end });
    running = end;
    points.push(end);
  }
  const minVal = Math.min(...points);
  const maxVal = Math.max(...points);
  const span = Math.max(maxVal - minVal, 1e-4);
  const pad = span * 0.14;
  const domainMin = minVal - pad;
  const domainMax = maxVal + pad;

  const width = 680;
  const leftMargin = 220;
  const rightMargin = 84;
  const plotWidth = width - leftMargin - rightMargin;
  const rowHeight = 28;
  const topMargin = 34;
  const totalRows = bars.length + 2; // base + steps + output
  const height = topMargin + totalRows * rowHeight + 24;
  const scaleX = (val) => leftMargin + ((val - domainMin) / (domainMax - domainMin)) * plotWidth;
  const decimals = explanation.unit === "mmse_points" ? 2 : 3;

  const rowsSvg = [];
  // Base row
  const baseX = scaleX(explanation.base_value);
  rowsSvg.push(`
    <g>
      <text x="${leftMargin - 10}" y="${topMargin + 17}" text-anchor="end">Base value E[f(x)]</text>
      <circle cx="${baseX}" cy="${topMargin + 13}" r="4.5" class="total"></circle>
      <text x="${baseX + 10}" y="${topMargin + 17}" class="value">${explanation.base_value.toFixed(decimals)}</text>
    </g>
  `);

  bars.forEach((bar, index) => {
    const y = topMargin + (index + 1) * rowHeight;
    const x1 = scaleX(Math.min(bar.start, bar.end));
    const x2 = scaleX(Math.max(bar.start, bar.end));
    const barW = Math.max(x2 - x1, 2);
    const prevX = scaleX(bar.start);
    const cls = bar.delta >= 0 ? "positive" : "negative";
    const textX = x2 + 8;
    rowsSvg.push(`
      <g>
        <line x1="${prevX}" y1="${y - rowHeight + 13}" x2="${prevX}" y2="${y + 4}" class="connector"></line>
        <text x="${leftMargin - 10}" y="${y + 17}" text-anchor="end">${escapeHTML(bar.label.length > 28 ? `${bar.label.slice(0, 26)}…` : bar.label)}</text>
        <rect x="${x1}" y="${y + 5}" width="${barW}" height="16" class="${cls}"></rect>
        <text x="${textX}" y="${y + 17}" class="value">${signed(bar.delta, decimals)}</text>
      </g>
    `);
  });

  const outY = topMargin + (bars.length + 1) * rowHeight;
  const outX = scaleX(explanation.output_value);
  const lastEndX = scaleX(running);
  rowsSvg.push(`
    <g>
      <line x1="${lastEndX}" y1="${outY - rowHeight + 13}" x2="${lastEndX}" y2="${outY + 4}" class="connector"></line>
      <text x="${leftMargin - 10}" y="${outY + 17}" text-anchor="end" style="font-weight:600">Model output f(x)</text>
      <circle cx="${outX}" cy="${outY + 13}" r="5" class="total"></circle>
      <text x="${outX + 10}" y="${outY + 17}" class="value" style="font-weight:600">${explanation.output_value.toFixed(decimals)}</text>
    </g>
  `);

  return `
    <div class="waterfall-wrap">
      <svg class="waterfall" viewBox="0 0 ${width} ${height}" role="img" aria-label="SHAP waterfall chart for ${escapeHTML(explanation.model)}">
        <line x1="${leftMargin}" y1="${topMargin - 10}" x2="${leftMargin + plotWidth}" y2="${topMargin - 10}" class="axis"></line>
        ${rowsSvg.join("")}
      </svg>
      <div class="waterfall-legend">
        <span><i class="legend-chip"></i>Positive SHAP (increases output)</span>
        <span><i class="legend-chip negative"></i>Negative SHAP (decreases output)</span>
      </div>
    </div>
  `;
}

function renderShapBreakdown(subject) {
  const container = document.querySelector("#shap-breakdown-body");
  if (!container || !subject.shap) return;
  const explanation = subject.shap[activeShapKey] || subject.shap.mlp_ad || subject.shap.xgboost_ad;
  if (!explanation) return;

  const isMmse = explanation.unit === "mmse_points";
  const decimals = isMmse ? 2 : 3;
  const topRows = explanation.contributions.slice(0, 12);

  container.innerHTML = `
    <div class="shap-summary-strip">
      <div><span class="score-label">EXPLAINER</span><strong class="mono">${escapeHTML(explanation.model)}</strong></div>
      <div><span class="score-label">BASE VALUE E[f(x)]</span><strong class="mono">${explanation.base_value.toFixed(decimals)}</strong></div>
      <div><span class="score-label">PREDICTION f(x)</span><strong class="mono">${explanation.output_value.toFixed(decimals)}${isMmse ? " / 30" : explanation.unit === "log-odds" ? " log-odds" : ""}</strong></div>
    </div>
    ${buildWaterfallSVG(explanation)}
    <table class="feature-table" aria-label="Per-test-case SHAP feature contributions">
      <thead><tr><th>Speech / Acoustic Feature</th><th>Raw Value</th><th>Z-Score</th><th>SHAP Impact</th></tr></thead>
      <tbody>
        ${topRows.map((item) => `
          <tr>
            <td class="mono">${escapeHTML(item.feature)}</td>
            <td class="mono">${item.raw_value === null || item.raw_value === undefined ? "imputed" : Number(item.raw_value).toFixed(3)}</td>
            <td class="mono">${signed(item.scaled_value, 2)}</td>
            <td class="mono ${item.shap_value >= 0 ? "shap-pos" : "shap-neg"}">${signed(item.shap_value, decimals)}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

function renderTestRunPanel(subject) {
  const panel = document.querySelector("#dataset-run-panel");
  const mlp = subject.models.residual_mlp;
  const xgb = subject.models.xgboost;
  const rf = subject.models.random_forest;
  const actualLabelText = subject.actual_ad === 1 ? "AD (1)" : "Healthy (0)";
  const mlpMatches = mlp.predicted_ad === subject.actual_ad;

  panel.hidden = false;
  panel.innerHTML = `
    <div class="section-heading" style="margin-top:16px">
      <div>
        <p class="eyebrow">TEST CASE RUN / SUBJECT ${escapeHTML(subject.dataset_id)}</p>
        <h3>Model predictions &amp; local SHAP attribution</h3>
      </div>
      <span class="dataset-tag">ACTUAL DATASET LABEL: ${actualLabelText} (${mlpMatches ? "MLP MATCH" : "MLP MISMATCH"})</span>
    </div>
    <div class="model-compare-grid">
      <div class="model-card primary">
        <span class="score-label">MULTI-TASK RESIDUAL MLP</span>
        <div class="model-card-score mono">${pct(mlp.ad_probability)}</div>
        <p class="field-hint">Class: <strong>${mlp.predicted_ad === 1 ? "AD (1)" : "Healthy (0)"}</strong> · Predicted MMSE: <strong class="mono">${score(mlp.predicted_mmse)}/30</strong> (test ground truth unavailable)</p>
      </div>
      <div class="model-card">
        <span class="score-label">XGBOOST BASELINE</span>
        <div class="model-card-score mono">${pct(xgb.ad_probability)}</div>
        <p class="field-hint">Predicted class: <strong>${xgb.predicted_ad === 1 ? "AD (1)" : "Healthy (0)"}</strong></p>
      </div>
      <div class="model-card">
        <span class="score-label">RANDOM FOREST BASELINE</span>
        <div class="model-card-score mono">${pct(rf.ad_probability)}</div>
        <p class="field-hint">Predicted class: <strong>${rf.predicted_ad === 1 ? "AD (1)" : "Healthy (0)"}</strong></p>
      </div>
    </div>
    <div class="shap-header">
      <div>
        <p class="eyebrow" style="margin-bottom:4px">PER-TEST-CASE SHAP EXPLAINABILITY</p>
        <p class="field-hint" style="margin:0">Feature attributions showing why the selected model produced this score for subject ${escapeHTML(subject.dataset_id)}.</p>
      </div>
      <div class="button-row" role="tablist" aria-label="SHAP explanation model">
        <button class="button small ${activeShapKey === "mlp_ad" ? "accent" : "secondary"}" data-shap-tab="mlp_ad" type="button">Residual MLP (AD)</button>
        <button class="button small ${activeShapKey === "mlp_mmse" ? "accent" : "secondary"}" data-shap-tab="mlp_mmse" type="button">Residual MLP (MMSE)</button>
        <button class="button small ${activeShapKey === "xgboost_ad" ? "accent" : "secondary"}" data-shap-tab="xgboost_ad" type="button">XGBoost (TreeSHAP)</button>
      </div>
    </div>
    <div id="shap-breakdown-body"></div>
  `;

  panel.querySelectorAll("[data-shap-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeShapKey = btn.dataset.shapTab;
      panel.querySelectorAll("[data-shap-tab]").forEach((other) => {
        const isActive = other.dataset.shapTab === activeShapKey;
        other.classList.toggle("accent", isActive);
        other.classList.toggle("secondary", !isActive);
      });
      renderShapBreakdown(subject);
    });
  });

  renderShapBreakdown(subject);
}

async function loadDatasetSubject() {
  const select = document.querySelector("#dataset-subject-select");
  const button = document.querySelector("#load-dataset-subject");
  const subjectId = select.value;
  const status = document.querySelector("#dataset-subject-status");
  const panel = document.querySelector("#dataset-run-panel");
  if (!subjectId) {
    datasetSubjectSelection = null;
    status.textContent = "Choose a held-out test subject first.";
    return;
  }
  datasetSubjectSelection = null;
  button.disabled = true;
  status.textContent = "Running 5-fold ensemble and computing per-test-case SHAP explanations…";
  try {
    const subject = await api(`/dataset/subjects/${encodeURIComponent(subjectId)}?include_shap=true`);
    document.querySelector("#patient-id").value = `TEST-${subject.dataset_id}`;
    document.querySelector("#age").value = subject.age;
    datasetSubjectSelection = subject;
    status.innerHTML = `<span class="dataset-tag">TEST CASE COMPLETE</span> Residual MLP AD prob: <strong class="mono">${pct(subject.predicted_ad_probability)}</strong> · Predicted MMSE: <strong class="mono">${score(subject.predicted_mmse)}/30</strong>.`;
    renderTestRunPanel(subject);
  } catch (error) {
    datasetSubjectSelection = null;
    panel.hidden = true;
    status.textContent = `Could not run test subject: ${formatError(error)}`;
  } finally {
    button.disabled = false;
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
    const mlp = datasetSubjectSelection.models.residual_mlp;
    const datasetNote = `Held-out test row ${datasetSubjectSelection.dataset_id}; Multi-Task Residual MLP AD prob ${pct(mlp.ad_probability)}, predicted MMSE ${score(mlp.predicted_mmse)}/30 (test MMSE ground truth unavailable).`;
    if (values.notes.length + datasetNote.length + 1 > 2000) {
      error.textContent = "Shorten session notes to make room for the test-case summary.";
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
        <div class="notice">The description is stored locally on this device in SQLite. Model evaluation and SHAP attribution run on the precomputed Tencent ASR feature tables in the Test-Case Runner.</div>
      </section>
    </div>
    <div class="field full" style="margin-top:24px">
      <label for="picture-description">Participant's picture description</label>
      <textarea id="picture-description" maxlength="${MAX_DESCRIPTION_CHARS}" rows="10" placeholder="Type the participant's description here…">${escapeHTML(session.description)}</textarea>
      <span class="field-hint"><span id="description-count">${session.description.length}</span> / ${MAX_DESCRIPTION_CHARS} characters</span>
    </div>
    <p id="description-status" class="field-hint" role="status" aria-live="polite"></p>
    <p id="description-error" class="record-error" role="alert"></p>
    <div class="button-row" style="margin-top:18px">
      <button class="button accent" id="save-description" type="button">Save description locally</button>
      <a class="button secondary" href="#/sessions">Session history</a>
    </div>`;
  watchPromptImage();
  const textarea = document.querySelector("#picture-description");
  textarea.addEventListener("input", () => {
    document.querySelector("#description-count").textContent = String(textarea.value.length);
  });
  document.querySelector("#save-description").addEventListener("click", () => saveDescription(sessionId));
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
    status.textContent = "Description saved locally on this device.";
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
      <div class="description-record">${session.description ? escapeHTML(session.description).replace(/\n/g, "<br>") : `<p class="muted">No description has been saved for this session.</p>`}</div>`;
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
      </tbody></table></div>` : `<div class="empty-state"><h3>No local records</h3><p>Saved participant descriptions appear here.</p><a class="button accent" href="#/screen">Create a record</a></div>`;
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

function modelTableRows(group) {
  const entries = [
    ["Random Forest", group.random_forest],
    ["XGBoost", group.xgboost],
    ["Multi-Task Residual MLP", group.residual_mlp],
  ];
  return entries.map(([name, m]) => `
    <tr>
      <td><strong>${name}</strong></td>
      <td class="mono">${pct(m.accuracy)}</td>
      <td class="mono">${pct(m.sensitivity)}</td>
      <td class="mono">${pct(m.specificity)}</td>
      <td class="mono">${pct(m.f1)}</td>
      <td class="mono">${score(m.auc, 3)}</td>
    </tr>
  `).join("");
}

function renderRocSvg(rocCurves, testEval) {
  const size = 300;
  const pad = 36;
  const plot = size - pad * 2;
  const sx = (v) => pad + v * plot;
  const sy = (v) => pad + (1 - v) * plot;
  const series = [
    { key: "random_forest", label: `RF (${score(testEval.random_forest.auc, 3)})`, color: "#4C72B0" },
    { key: "xgboost", label: `XGB (${score(testEval.xgboost.auc, 3)})`, color: "#55A868" },
    { key: "residual_mlp", label: `MLP (${score(testEval.residual_mlp.auc, 3)})`, color: "#b94b32" },
  ];
  const lines = series.map((s) => {
    const curve = rocCurves[s.key];
    const pts = curve.fpr.map((x, i) => `${sx(x).toFixed(1)},${sy(curve.tpr[i]).toFixed(1)}`).join(" ");
    return `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts}"></polyline>`;
  }).join("");
  return `
    <div class="chart-card">
      <h3>Held-out test ROC curves</h3>
      <svg viewBox="0 0 ${size} ${size}" class="roc-svg" role="img" aria-label="ROC curve comparison across Random Forest, XGBoost, and Multi-Task Residual MLP">
        <rect x="${pad}" y="${pad}" width="${plot}" height="${plot}" fill="none" stroke="var(--rule)"></rect>
        <line x1="${pad}" y1="${pad + plot}" x2="${pad + plot}" y2="${pad}" stroke="var(--muted)" stroke-dasharray="4 4"></line>
        ${lines}
        <text x="${pad + plot / 2}" y="${size - 8}" text-anchor="middle" class="chart-axis">False Positive Rate</text>
        <text x="12" y="${pad + plot / 2}" text-anchor="middle" transform="rotate(-90 12 ${pad + plot / 2})" class="chart-axis">True Positive Rate</text>
      </svg>
      <div class="roc-legend">${series.map((s) => `<span><i style="background:${s.color}"></i>${s.label}</span>`).join("")}</div>
    </div>
  `;
}

function renderConfusionMatrix(cm) {
  const [[tn, fp], [fn, tp]] = cm;
  return `
    <div class="chart-card">
      <h3>Residual MLP test confusion matrix</h3>
      <div class="cm-grid">
        <div class="cm-corner"></div><div class="cm-col-head">Pred Healthy</div><div class="cm-col-head">Pred AD</div>
        <div class="cm-row-head">Actual Healthy</div><div class="cm-cell hit"><strong class="mono">${tn}</strong><span>TN</span></div><div class="cm-cell"><strong class="mono">${fp}</strong><span>FP</span></div>
        <div class="cm-row-head">Actual AD</div><div class="cm-cell"><strong class="mono">${fn}</strong><span>FN</span></div><div class="cm-cell hit"><strong class="mono">${tp}</strong><span>TP</span></div>
      </div>
    </div>
  `;
}

function renderGlobalShapBar(topFeatures) {
  if (!topFeatures || !topFeatures.length) return "";
  const maxVal = Math.max(...topFeatures.map((f) => f.mean_abs_shap), 1e-6);
  return `
    <section class="metrics-block">
      <h3>Global speech biomarker importance (Mean |SHAP|, held-out test)</h3>
      <div class="global-shap-list">
        ${topFeatures.slice(0, 12).map((item) => `
          <div class="global-shap-row">
            <span class="mono global-shap-name">${escapeHTML(item.feature)}</span>
            <div class="global-shap-track"><div class="global-shap-fill" style="width:${((item.mean_abs_shap / maxVal) * 100).toFixed(1)}%"></div></div>
            <span class="mono global-shap-val">${item.mean_abs_shap.toFixed(4)}</span>
          </div>
        `).join("")}
      </div>
    </section>
  `;
}

function renderAbout() {
  setNavigation("about");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / METHOD & METRICS", "Dual-modeling pipeline & Residual MLP", "Compares Random Forest and XGBoost baselines against a PyTorch Multi-Task Residual MLP under speaker-independent 5-fold StratifiedGroupKFold cross-validation, with SHAP explainability.")}
    <section class="dataset-metrics" aria-labelledby="dataset-metrics-title">
      <p class="eyebrow">MODEL EVALUATION</p>
      <h2 id="dataset-metrics-title">Validation &amp; held-out test metrics</h2>
      <p class="field-hint">Dataset evaluation results loaded from the trained 5-fold artifacts. Not clinical validation; test MMSE ground truth is absent.</p>
      <div id="dataset-metrics-content" class="loading" role="status" aria-live="polite">Loading saved evaluation metrics…</div>
    </section>
    <hr class="rule">
    <div class="info-row"><span class="info-index">01</span><div><h3>Array statistics &amp; cleaning</h3><p>Parses stringified <code>CTP_MFCC</code> and <code>CTP_TF-IDF</code> vectors into <code>mean</code>, <code>std</code>, and <code>max</code> summary features alongside numeric acoustic/linguistic columns, then removes features with &gt;50% training missingness.</p></div></div>
    <div class="info-row"><span class="info-index">02</span><div><h3>In-fold ClinicalPreprocessor</h3><p>Inside each of the 5 <code>StratifiedGroupKFold</code> splits: median imputation, zero-variance pruning, Pearson multicollinearity filtering (<code>|r| &gt; 0.85</code>), <code>StandardScaler</code>, and Random Forest RFE selecting up to 25 biomarkers.</p></div></div>
    <div class="info-row"><span class="info-index">03</span><div><h3>Classical vs. Multi-Task Residual MLP</h3><p>Trains Random Forest (200 trees) and XGBoost (120 trees) AD classifiers alongside a PyTorch <code>MultiTaskResidualMLP</code> (<code>ResidualBlock</code> with <code>BatchNorm1d</code>, <code>GELU</code>, <code>Dropout(0.4)</code>) optimizing joint binary AD cross-entropy and masked <code>SmoothL1Loss</code> for MMSE (0–30).</p></div></div>
    <div class="info-row"><span class="info-index">04</span><div><h3>Global &amp; per-test-case SHAP</h3><p>Uses <code>shap.TreeExplainer</code> (XGBoost) and <code>shap.KernelExplainer</code> (Residual MLP AD &amp; MMSE heads) to surface exact feature attributions for every individual test case run as well as global cohort biomarker rankings.</p></div></div>
  </article>`;
  loadAboutMetrics();
}

async function loadAboutMetrics() {
  const target = document.querySelector("#dataset-metrics-content");
  try {
    const metrics = await api("/dataset/metrics");
    if (!target.isConnected) return;
    target.classList.remove("loading");
    target.innerHTML = `
      <p class="field-hint">${escapeHTML(metrics.dataset)} · ${metrics.train_rows} train rows · ${metrics.test_rows} held-out test rows · ${metrics.features_retained_after_missingness} retained features (${metrics.selected_features_per_fold} selected per fold via RFE) · age/sex ${metrics.age_sex_features_enabled ? "enabled" : "excluded"}</p>
      <section class="metrics-block">
        <h3>5-fold speaker-independent OOF validation</h3>
        <div class="table-wrap"><table class="session-table">
          <thead><tr><th>Model</th><th>Accuracy</th><th>Sensitivity</th><th>Specificity</th><th>F1-Score</th><th>ROC-AUC</th></tr></thead>
          <tbody>${modelTableRows(metrics.oof_validation)}</tbody>
        </table></div>
        <p class="field-hint" style="margin-top:10px">Multi-Task Residual MLP OOF MMSE RMSE (0–30 scale, ${metrics.mmse.train_rows_with_ground_truth} labeled train rows): <strong class="mono">${score(metrics.mmse.oof_rmse, 3)}</strong></p>
      </section>
      <section class="metrics-block">
        <h3>Held-out test set evaluation (n=${metrics.test_rows})</h3>
        <div class="table-wrap"><table class="session-table">
          <thead><tr><th>Model</th><th>Accuracy</th><th>Sensitivity</th><th>Specificity</th><th>F1-Score</th><th>ROC-AUC</th></tr></thead>
          <tbody>${modelTableRows(metrics.test_evaluation)}</tbody>
        </table></div>
      </section>
      <div class="charts-grid">
        ${renderRocSvg(metrics.roc_curves, metrics.test_evaluation)}
        ${renderConfusionMatrix(metrics.test_evaluation.residual_mlp.confusion_matrix)}
      </div>
      ${renderGlobalShapBar(metrics.global_shap?.top_features)}
    `;
  } catch (error) {
    if (!target.isConnected) return;
    target.className = "error-panel";
    target.textContent = `Evaluation metrics unavailable: ${formatError(error)}`;
  }
}

function renderLimitations() {
  setNavigation("limitations");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / LIMITATIONS", "Scope and limitations", "The following constraints should guide interpretation and future work.")}
    <hr class="rule">
    <div class="info-row"><span class="info-index">DATA</span><div><h3>Small-sample dataset</h3><p>The Tencent ASR split contains 108 training and 48 held-out test rows. Cross-validation and test metrics reflect this cohort only and do not establish clinical generalization.</p></div></div>
    <div class="info-row"><span class="info-index">MMSE</span><div><h3>Missing test MMSE ground truth</h3><p>Held-out test rows do not include measured MMSE labels; test MMSE values shown in the Test-Case Runner are Multi-Task Residual MLP predictions only.</p></div></div>
    <div class="info-row"><span class="info-index">SHAP</span><div><h3>Attribution scope</h3><p>SHAP explains how the trained models weigh the 25 selected precomputed features for a given subject; feature attribution does not imply causal clinical biomarkers.</p></div></div>
    <div class="info-row"><span class="info-index">USE</span><div><h3>Not a diagnostic tool</h3><p>All predictions stay local on this device and are strictly for research demonstration. Clinical judgment remains with qualified professionals.</p></div></div>
  </article>`;
}

function renderRoadmap() {
  setNavigation("roadmap");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / ROADMAP", "Development sequence", "Planned extensions beyond the current precomputed tabular dual-modeling workspace.")}
    <hr class="rule">
    <div class="info-row"><span class="info-index">NOW</span><div><h3>Dual-modeling + per-case SHAP</h3><p>Compares Random Forest, XGBoost, and Multi-Task Residual MLP across 5 speaker-independent folds with interactive per-test-case SHAP waterfalls.</p></div></div>
    <div class="info-row"><span class="info-index">NEXT</span><div><h3>Live feature extraction pipeline</h3><p>Integrate documented acoustic (MFCC, prosody, pause dynamics) and ASR transcript feature extractors so newly recorded Cookie Theft sessions can be scored directly.</p></div></div>
    <div class="info-row"><span class="info-index">LATER</span><div><h3>External cohort validation</h3><p>Evaluate calibration and subgroup performance across multi-center clinical datasets before considering clinical deployment.</p></div></div>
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
