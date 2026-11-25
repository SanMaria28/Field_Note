const app = document.querySelector("#app");
const demoBadge = document.querySelector("#demo-badge");
const toast = document.querySelector("#toast");
const badgeText = "DEMO MODE - PLACEHOLDER OUTPUT, NOT A REAL PREDICTION";
let demoMode = false;
let flowSessionId = "";
let flowStep = 0;
let flowFeatures = null;
let flowResult = null;
let activeSession = null;
let audioRecorder = null;
let audioStream = null;
let audioChunks = [];
let audioBlob = null;
let audioObjectUrl = "";
let audioRemaining = 120;
let timerHandle = null;
let meterFrame = null;
let meterAnalyser = null;
let audioContext = null;
let toastHandle = null;

const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const pct = (value) => `${(Number(value) * 100).toFixed(0)}%`;
const score = (value, digits = 1) => Number(value).toFixed(digits);
const stamp = (value) => value ? new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—";
const route = () => location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, options);
  const type = response.headers.get("content-type") || "";
  const body = type.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) throw new Error(body?.detail || body || `Request failed (${response.status})`);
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

async function loadConfig() {
  try {
    const config = await api("/config");
    demoMode = config.demo_mode;
    demoBadge.hidden = !demoMode;
    demoBadge.textContent = badgeText;
  } catch (error) {
    demoBadge.hidden = false;
    demoBadge.textContent = "MODEL CONFIGURATION UNAVAILABLE";
    notify(formatError(error));
  }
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

function badgeSynthetic(session) {
  return session?.synthetic ? `<span class="synthetic-tag">SYNTHETIC</span>` : "";
}

function bandMarkup(band) {
  const safeBand = ["Low", "Moderate", "High"].includes(band) ? band : "Unrated";
  return `<span class="risk-band band-${safeBand.toLowerCase()}"><i class="band-marker" aria-hidden="true"></i>${escapeHTML(safeBand)}</span>`;
}

function stepsMarkup(current = 0) {
  const labels = ["Prompt", "Record", "Biomarkers", "Triage"];
  return `<div class="step-strip" aria-label="Screening workflow">${labels.map((label, index) => `
    <div class="step-item" ${index + 1 === current ? 'aria-current="step"' : ""}>
      <span class="step-num">${String(index + 1).padStart(2, "0")}</span><span class="step-label">${label}</span>
    </div>`).join("")}</div>`;
}

function renderIntake() {
  setNavigation("screen");
  app.innerHTML = `
    <div class="intro-grid">
      <div>${pageTitle("CLINICIAN WORKSPACE / SCREENING", "A structured listening session", "A local decision-support prototype for observing acoustic and linguistic biomarkers. This workflow does not provide a diagnosis.")}</div>
      <aside class="intro-note"><strong>USE WITH JUDGMENT</strong>This prototype uses placeholder outputs, not a trained model. Do not enter identifying patient details.</aside>
    </div>
    ${stepsMarkup()}
    <section class="intake-wrap" aria-labelledby="intake-title">
      <div class="section-heading"><div><p class="eyebrow">SESSION INTAKE</p><h2 id="intake-title">Create a new session</h2></div></div>
      <form id="intake-form">
        <div class="form-grid">
          <div class="field"><label for="patient-id">Patient ID or pseudonym</label><input id="patient-id" name="patient_id" required maxlength="80" autocomplete="off" placeholder="e.g. CASE-014"></div>
          <div class="field"><label for="age">Age</label><input id="age" name="age" type="number" min="18" max="120" required inputmode="numeric"></div>
          <div class="field"><label for="sex">Sex</label><select id="sex" name="sex" required><option value="">Select…</option><option>Female</option><option>Male</option><option>Another identity</option><option>Prefer not to say</option></select></div>
          <div class="field"><label for="language">Language spoken during session</label><input id="language" name="language" required maxlength="80" placeholder="e.g. English"></div>
          <div class="field"><label for="clinician">Clinician name or initials</label><input id="clinician" name="clinician" required maxlength="100" placeholder="No real name required"></div>
          <div class="field full"><label for="notes">Session notes <span class="muted">(optional)</span></label><textarea id="notes" name="notes" maxlength="2000" placeholder="Context relevant to this screening session"></textarea></div>
        </div>
        <p class="field-hint">Use a pseudonym or study code. Session records and recordings are stored only on this device.</p>
        <div class="form-actions"><button class="button accent" type="submit">Begin screening <span aria-hidden="true">→</span></button><span id="intake-error" class="record-error" role="alert"></span></div>
      </form>
    </section>
    <hr class="rule">
    <section class="case-band">
      <div><p class="eyebrow">DEMONSTRATION CASES</p><p>Load synthetic records to explore results and comparison without recording audio. Each is marked SYNTHETIC throughout.</p></div>
      <div class="case-buttons">
        <button class="button secondary small" data-sample="baseline" type="button">Load SYNTHETIC baseline</button>
        <button class="button secondary small" data-sample="followup" type="button">Load SYNTHETIC follow-up</button>
        <button class="button secondary small" data-sample="standalone" type="button">Load SYNTHETIC standalone</button>
      </div>
    </section>
  `;
  document.querySelector("#intake-form").addEventListener("submit", createIntake);
  document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", () => loadSample(button.dataset.sample)));
}

async function createIntake(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const error = document.querySelector("#intake-error");
  error.textContent = "";
  const values = Object.fromEntries(new FormData(form));
  values.age = Number(values.age);
  try {
    const session = await api("/sessions", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values) });
    flowSessionId = session.id;
    flowStep = 1;
    flowFeatures = null;
    flowResult = null;
    renderFlow();
  } catch (failure) {
    error.textContent = formatError(failure);
  }
}

async function loadSample(sampleCase) {
  try {
    const session = await api("/samples", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ case: sampleCase }) });
    notify("Synthetic demonstration session loaded.");
    location.hash = `#/session/${session.id}`;
    if (route()[0] === "session") renderSession(session.id);
  } catch (error) {
    notify(formatError(error));
  }
}

function flowFrame(title, step, content) {
  return `
    <div class="flow-head">
      <div><p class="eyebrow">SCREENING SESSION ${step === 4 ? "" : badgeSynthetic(activeSession)}</p><h1>${escapeHTML(title)}</h1></div>
      <span class="flow-step-indicator">STEP ${String(step).padStart(2, "0")} / 04</span>
    </div>
    <div class="flow-progress" aria-label="Step ${step} of 4"><span style="width:${step * 25}%"></span></div>
    ${stepsMarkup(step)}
    ${content}
  `;
}

async function renderFlow() {
  if (!flowSessionId) return renderIntake();
  app.innerHTML = `<p class="loading">Loading session…</p>`;
  try {
    activeSession = await api(`/sessions/${encodeURIComponent(flowSessionId)}`);
  } catch (error) {
    app.innerHTML = `<div class="error-panel">${escapeHTML(formatError(error))}</div><button class="button secondary" data-back type="button">Return to intake</button>`;
    document.querySelector("[data-back]").addEventListener("click", () => { flowSessionId = ""; renderIntake(); });
    return;
  }
  if (flowStep === 1) renderPrompt();
  else if (flowStep === 2) renderRecorder();
  else if (flowStep === 3) renderBiomarkers();
  else if (flowStep === 4 && flowResult) renderTriage();
  else renderPrompt();
  app.focus({ preventScroll: true });
}

function renderPrompt() {
  app.innerHTML = flowFrame("Describe what is happening", 1, `
    <div class="prompt-layout">
      <div>
        <div class="prompt-image">
          <img src="/assets/cookie_theft.png" alt="Cookie Theft picture prompt" id="prompt-image">
          <div class="image-placeholder" id="image-placeholder" hidden><strong>PICTURE NOT AVAILABLE</strong>Place the supplied file at<br><code>/assets/cookie_theft.png</code></div>
        </div>
        <p class="field-hint">Prompt image: Cookie Theft scene. Supplied locally by the project owner.</p>
      </div>
      <section class="instructions">
        <h3>Instructions for the patient</h3>
        <p>“Please tell me everything you see happening in this picture.”</p>
        <p>Allow the patient to describe the scene in their own words. Avoid interrupting or supplying details.</p>
        <ul><li>Speak naturally and at a comfortable pace.</li><li>The recording will last up to two minutes.</li><li>Ask permission before recording.</li></ul>
        <div class="placeholder-callout">This is a screening prototype. It is not a diagnostic instrument.</div>
        <div class="form-actions"><button class="button accent" id="to-record" type="button">Continue to recording <span aria-hidden="true">→</span></button><button class="button secondary" id="cancel-flow" type="button">Save and leave</button></div>
      </section>
    </div>`);
  const image = document.querySelector("#prompt-image");
  image.addEventListener("error", () => {
    image.hidden = true;
    document.querySelector("#image-placeholder").hidden = false;
  });
  document.querySelector("#to-record").addEventListener("click", () => { flowStep = 2; renderFlow(); });
  document.querySelector("#cancel-flow").addEventListener("click", () => { location.hash = "#/sessions"; });
}

function stopMeter() {
  if (meterFrame) cancelAnimationFrame(meterFrame);
  meterFrame = null;
}

function closeAudioTracks() {
  stopMeter();
  if (timerHandle) clearInterval(timerHandle);
  timerHandle = null;
  if (audioStream) audioStream.getTracks().forEach((track) => track.stop());
  audioStream = null;
  if (audioContext && audioContext.state !== "closed") audioContext.close();
  audioContext = null;
  meterAnalyser = null;
}

function renderTimer() {
  const timer = document.querySelector("#record-timer");
  if (!timer) return;
  const mins = Math.floor(audioRemaining / 60).toString().padStart(2, "0");
  const secs = (audioRemaining % 60).toString().padStart(2, "0");
  timer.textContent = `${mins}:${secs}`;
}

function updateRecorderUI() {
  const start = document.querySelector("#record-start");
  const pause = document.querySelector("#record-pause");
  const stop = document.querySelector("#record-stop");
  const again = document.querySelector("#record-again");
  const next = document.querySelector("#to-biomarkers");
  const state = document.querySelector("#record-state");
  if (!start) return;
  const recording = audioRecorder?.state === "recording";
  const paused = audioRecorder?.state === "paused";
  start.disabled = recording;
  start.textContent = paused ? "Resume" : (audioRecorder ? "Recording saved" : "Start recording");
  start.disabled = recording || !!audioBlob;
  pause.disabled = !recording;
  stop.disabled = !(recording || paused);
  again.hidden = !audioBlob;
  next.disabled = !audioBlob || !activeSession?.audio_path;
  state.textContent = recording ? "Recording" : paused ? "Paused" : audioBlob ? "Recording saved locally" : "Ready";
  state.classList.toggle("live", recording);
  renderTimer();
}

async function startRecording() {
  const errorNode = document.querySelector("#record-error");
  errorNode.textContent = "";
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    errorNode.textContent = "This browser does not support microphone recording. Try a current browser with microphone access.";
    return;
  }
  try {
    if (audioRecorder?.state === "paused") {
      audioRecorder.resume();
      timerHandle = setInterval(tickRecording, 1000);
      updateRecorderUI();
      return;
    }
    audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    audioRemaining = 120;
    audioBlob = null;
    activeSession.audio_path = null;
    if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
    audioObjectUrl = "";
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    meterAnalyser = audioContext.createAnalyser();
    meterAnalyser.fftSize = 256;
    audioContext.createMediaStreamSource(audioStream).connect(meterAnalyser);
    audioRecorder = new MediaRecorder(audioStream);
    audioRecorder.ondataavailable = (event) => { if (event.data.size) audioChunks.push(event.data); };
    audioRecorder.onstop = async () => {
      stopMeter();
      if (!audioChunks.length) {
        const errorNode = document.querySelector("#record-error");
        if (errorNode) errorNode.textContent = "No audio was captured. Please try recording again.";
        closeAudioTracks();
        updateRecorderUI();
        return;
      }
      audioBlob = new Blob(audioChunks, { type: audioRecorder.mimeType || "audio/webm" });
      audioObjectUrl = URL.createObjectURL(audioBlob);
      const playback = document.querySelector("#audio-playback");
      if (playback) {
        playback.src = audioObjectUrl;
        playback.hidden = false;
      }
      const stateNode = document.querySelector("#record-state");
      if (stateNode) stateNode.textContent = "Saving recording locally…";
      try {
        await api(`/sessions/${encodeURIComponent(flowSessionId)}/audio`, {
          method: "PUT", headers: { "Content-Type": audioBlob.type || "application/octet-stream" }, body: audioBlob,
        });
        if (activeSession) activeSession.audio_path = true;
        const errorNode = document.querySelector("#record-error");
        if (errorNode) errorNode.textContent = "";
      } catch (failure) {
        const errorNode = document.querySelector("#record-error");
        if (errorNode) errorNode.textContent = `Recording could not be saved: ${formatError(failure)}`;
      } finally {
        closeAudioTracks();
        updateRecorderUI();
      }
    };
    audioRecorder.start();
    drawMeter();
    timerHandle = setInterval(tickRecording, 1000);
    updateRecorderUI();
  } catch (error) {
    const denied = error.name === "NotAllowedError" || error.name === "PermissionDeniedError";
    const missing = error.name === "NotFoundError" || error.name === "DevicesNotFoundError";
    errorNode.textContent = denied
      ? "Microphone permission was denied. Allow microphone access in browser settings, then try again."
      : missing
        ? "No microphone was found. Connect a microphone or load a synthetic demo session."
        : `Microphone could not be started: ${formatError(error)}`;
    closeAudioTracks();
  }
}

function tickRecording() {
  if (audioRemaining > 0) audioRemaining -= 1;
  renderTimer();
  if (audioRemaining <= 0 && audioRecorder && audioRecorder.state !== "inactive") audioRecorder.stop();
}

function drawMeter() {
  const path = document.querySelector("#live-wave-path");
  if (!path || !meterAnalyser) return;
  const values = new Uint8Array(meterAnalyser.fftSize);
  const points = 90;
  const update = () => {
    if (!meterAnalyser || !document.querySelector("#live-wave-path")) return;
    meterAnalyser.getByteTimeDomainData(values);
    const coords = [];
    for (let index = 0; index < points; index += 1) {
      const sampleIndex = Math.floor(index * values.length / points);
      const y = 55 - ((values[sampleIndex] - 128) / 128) * 40;
      coords.push(`${index === 0 ? "M" : "L"}${(index * 760 / (points - 1)).toFixed(1)} ${y.toFixed(1)}`);
    }
    path.setAttribute("d", coords.join(" "));
    meterFrame = requestAnimationFrame(update);
  };
  update();
}

function renderRecorder() {
  app.innerHTML = flowFrame("Record the description", 2, `
    <div class="recorder-layout">
      <p class="lede">With permission, record up to two minutes of the patient's description. The audio is stored locally with this session.</p>
      <div class="timer-line"><span class="timer mono" id="record-timer" aria-live="off">02:00</span><span id="record-state" class="record-state">Ready</span></div>
      <svg class="live-wave" viewBox="0 0 760 110" preserveAspectRatio="none" role="img" aria-label="Live microphone level waveform"><path id="live-wave-path" d="M0 55h760"></path></svg>
      <div class="button-row">
        <button class="button accent" id="record-start" type="button">Start recording</button>
        <button class="button secondary" id="record-pause" type="button" disabled>Pause</button>
        <button class="button secondary" id="record-stop" type="button" disabled>Stop</button>
        <button class="button secondary" id="record-again" type="button" hidden>Re-record</button>
      </div>
      <p id="record-error" class="record-error" role="alert"></p>
      <audio id="audio-playback" class="audio-playback" controls hidden aria-label="Playback of recorded audio"></audio>
      <div class="form-actions"><button class="button secondary" id="back-prompt" type="button">← Prompt</button><button class="button accent" id="to-biomarkers" type="button" disabled>Continue to biomarkers →</button></div>
    </div>`);
  document.querySelector("#record-start").addEventListener("click", startRecording);
  document.querySelector("#record-pause").addEventListener("click", () => {
    if (audioRecorder?.state === "recording") {
      audioRecorder.pause();
      clearInterval(timerHandle);
      timerHandle = null;
      updateRecorderUI();
    }
  });
  document.querySelector("#record-stop").addEventListener("click", () => {
    if (audioRecorder && audioRecorder.state !== "inactive") audioRecorder.stop();
  });
  document.querySelector("#record-again").addEventListener("click", () => {
    audioRecorder = null;
    audioBlob = null;
    audioRemaining = 120;
    document.querySelector("#audio-playback").hidden = true;
    document.querySelector("#record-error").textContent = "";
    updateRecorderUI();
  });
  document.querySelector("#back-prompt").addEventListener("click", () => { closeAudioTracks(); flowStep = 1; renderFlow(); });
  document.querySelector("#to-biomarkers").addEventListener("click", () => { closeAudioTracks(); flowStep = 3; renderFlow(); });
  updateRecorderUI();
}

function renderBiomarkers() {
  app.innerHTML = flowFrame("Biomarker panel", 3, `
    <div class="process-panel">
      <div class="processing-state"><div class="processing-mark" aria-hidden="true">03</div><div><h3>Feature extraction has not been implemented</h3><p class="muted">The audio is retained locally, but no signal processing or speech analysis runs in this prototype.</p></div></div>
      <div id="feature-results"></div>
      <div class="button-row"><button class="button secondary" id="back-record" type="button">← Recording</button><button class="button accent" id="analyze-button" type="button">Show placeholder biomarkers →</button></div>
      <p id="analysis-error" class="record-error" role="alert"></p>
    </div>`);
  document.querySelector("#back-record").addEventListener("click", () => { flowStep = 2; renderFlow(); });
  const analyzeButton = document.querySelector("#analyze-button");
  analyzeButton.onclick = async () => {
    analyzeButton.disabled = true;
    analyzeButton.textContent = "Preparing placeholder output…";
    document.querySelector("#analysis-error").textContent = "";
    try {
      const response = await api(`/sessions/${encodeURIComponent(flowSessionId)}/analyze`, { method: "POST" });
      flowFeatures = response.features;
      flowResult = response.result;
      const rows = Object.entries(flowFeatures).map(([name, value]) => `<tr><td>${escapeHTML(name)}</td><td>${escapeHTML(value)}</td></tr>`).join("");
      document.querySelector("#feature-results").innerHTML = `<div class="placeholder-callout">PLACEHOLDER VALUES — these are fixed demonstration values, not measurements from the recording.</div><table class="feature-table"><thead><tr><th>Feature</th><th>Illustrative value</th></tr></thead><tbody>${rows}</tbody></table>`;
      analyzeButton.textContent = "Continue to triage →";
      analyzeButton.disabled = false;
      analyzeButton.onclick = () => { flowStep = 4; renderFlow(); };
    } catch (error) {
      document.querySelector("#analysis-error").textContent = formatError(error);
      analyzeButton.textContent = "Try placeholder processing again";
      analyzeButton.disabled = false;
    }
  };
}

function waterfallSVG(result) {
  const items = Object.entries(result.contributions || {});
  const left = 235;
  const plotWidth = 455;
  const chartTop = 34;
  const rowHeight = 38;
  const height = chartTop + (items.length + 2) * rowHeight + 20;
  const x = (value) => left + Math.max(0, Math.min(1, value)) * plotWidth;
  let cumulative = Number(result.base_value);
  const rows = [];
  rows.push(`<text x="0" y="${chartTop + 16}">Base value</text><rect class="total" x="${left}" y="${chartTop}" width="${Math.max(1, x(cumulative) - left)}" height="22"></rect><text class="value" x="${x(cumulative) + 8}" y="${chartTop + 15}">${score(cumulative, 2)}</text>`);
  let previousX = x(cumulative);
  items.forEach(([name, raw], index) => {
    const contribution = Number(raw);
    const next = cumulative + contribution;
    const top = chartTop + (index + 1) * rowHeight;
    const start = x(Math.min(cumulative, next));
    const width = Math.max(1, Math.abs(x(next) - x(cumulative)));
    if (index === 0) rows.push(`<line class="axis" x1="${left}" y1="${top - 8}" x2="${left + plotWidth}" y2="${top - 8}"></line>`);
    rows.push(`<line class="connector" x1="${previousX}" y1="${top - 8}" x2="${previousX}" y2="${top}"></line>`);
    rows.push(`<text x="0" y="${top + 16}">${escapeHTML(name)}</text><rect class="${contribution >= 0 ? "positive" : "negative"}" x="${start}" y="${top}" width="${width}" height="22"></rect><text class="value" x="${Math.min(left + plotWidth - 34, Math.max(left, x(next)) + 7)}" y="${top + 15}">${contribution > 0 ? "+" : ""}${score(contribution, 2)}</text>`);
    cumulative = next;
    previousX = x(cumulative);
  });
  const finalY = chartTop + (items.length + 1) * rowHeight;
  rows.push(`<line class="connector" x1="${previousX}" y1="${finalY - 8}" x2="${previousX}" y2="${finalY}"></line><text x="0" y="${finalY + 16}">Model output</text><rect class="total" x="${left}" y="${finalY}" width="${Math.max(1, x(Number(result.risk_probability)) - left)}" height="22"></rect><text class="value" x="${x(Number(result.risk_probability)) + 8}" y="${finalY + 15}">${score(result.risk_probability, 2)}</text>`);
  return `<svg class="waterfall" viewBox="0 0 760 ${height}" role="img" aria-label="Waterfall of placeholder feature contributions to model output">${rows.join("")}<line class="axis" x1="${left}" y1="${height - 6}" x2="${left + plotWidth}" y2="${height - 6}"></line><text x="${left}" y="${height - 1}">0.00</text><text x="${left + plotWidth / 2 - 12}" y="${height - 1}">0.50</text><text x="${left + plotWidth - 22}" y="${height - 1}">1.00</text></svg>`;
}

function mmseRuler(value) {
  const start = 10;
  const width = 460;
  const ticks = Array.from({ length: 31 }, (_, number) => {
    const xx = start + number * width / 30;
    const major = number % 10 === 0;
    return `<line class="${major ? "major" : ""}" x1="${xx}" y1="${major ? 12 : 20}" x2="${xx}" y2="31"></line>${major ? `<text x="${xx - 5}" y="48">${number}</text>` : ""}`;
  }).join("");
  return `<svg class="mmse-ruler" viewBox="0 0 480 52" role="img" aria-label="MMSE placeholder estimate on a scale from zero to thirty">${ticks}<circle class="score-marker" cx="${start + Number(value) * width / 30}" cy="18" r="5"></circle></svg>`;
}

function resultMarkup(session, includeReview = true, suppressHeaderBadges = false) {
  const result = session.result;
  if (!result) return `<div class="empty-state"><h3>No result yet</h3><p>Continue the four-step screening flow to generate a placeholder result.</p><button class="button accent" data-resume="${escapeHTML(session.id)}" type="button">Continue screening</button></div>`;
  const scoreGrid = `
    <div class="result-score-grid">
      <div><span class="score-label">Alzheimer's risk probability</span><div class="risk-score">${pct(result.risk_probability)}</div>${bandMarkup(result.risk_band)}<p class="field-hint">${escapeHTML(result.risk_threshold_label || "Placeholder risk band")}</p></div>
      <div><span class="score-label">MMSE estimate / 30</span><div class="mmse-score">${score(result.mmse)}</div>${mmseRuler(result.mmse)}<p class="field-hint">Placeholder estimate · scale shown for reference only</p></div>
    </div>`;
  return `
    ${!suppressHeaderBadges && demoMode ? `<p class="demo-badge">${badgeText}</p>` : ""}
    ${!suppressHeaderBadges && session.synthetic ? `<p>${badgeSynthetic(session)} <span class="field-hint">Synthetic demonstration record — no patient data.</span></p>` : ""}
    ${scoreGrid}
    <section aria-labelledby="waterfall-title">
      <div class="section-heading"><div><p class="eyebrow">EXPLANATION / PLACEHOLDER</p><h2 id="waterfall-title">Contribution waterfall</h2></div><span class="field-hint">Base value → individual contributions → model output</span></div>
      <div class="waterfall-wrap">${waterfallSVG(result)}</div>
      <div class="waterfall-legend"><span><i class="legend-chip"></i>Pushes output higher</span><span><i class="legend-chip negative"></i>Pushes output lower</span></div>
      <p class="field-hint">Illustrative SHAP-style layout only. Contributions are deterministic stub values and are not clinical explanations.</p>
    </section>
    ${includeReview ? reviewMarkup(session) : ""}`;
}

function reviewMarkup(session) {
  const decision = session.clinician_decision;
  const audit = session.audit || [];
  return `
    <section class="review-panel" aria-labelledby="review-title">
      <div class="section-heading"><div><p class="eyebrow">HUMAN REVIEW</p><h2 id="review-title">Clinician decision</h2></div>${decision ? `<span class="risk-band">Recorded: ${escapeHTML(decision.judgment)}</span>` : `<span class="field-hint">Awaiting clinician review</span>`}</div>
      <div class="review-grid">
        <div>
          <p class="muted">Accept the placeholder suggestion, or record a clinician judgment. An override requires a note and is added to the audit trail.</p>
          <div class="field"><label for="review-action">Review action</label><select id="review-action"><option value="accept">Accept suggested band (${escapeHTML(session.result?.risk_band || "—")})</option><option value="override">Override with my judgment</option></select></div>
          <div class="field" id="judgment-wrap" hidden><label for="review-judgment">Clinician judgment</label><select id="review-judgment"><option value="">Select a band…</option><option>Low</option><option>Moderate</option><option>High</option></select></div>
          <div class="field" style="margin-top:12px"><label for="review-note">Review note <span id="note-required" class="muted">(optional for acceptance)</span></label><textarea id="review-note" maxlength="2000" placeholder="Required when overriding"></textarea></div>
          <p id="review-error" class="record-error" role="alert"></p>
          <button class="button secondary small" id="save-review" type="button">${decision ? "Update clinician review" : "Save clinician review"}</button>
        </div>
        <div><h3>Audit trail</h3>${audit.length ? `<ol class="audit-list">${audit.map((entry) => `<li><span class="audit-meta">${escapeHTML(stamp(entry.timestamp))} · ${escapeHTML(entry.who)} · ${entry.action === "override" ? "Override" : "Accepted suggestion"}</span>${entry.previous_decision ? `${escapeHTML(entry.previous_decision)} → ` : ""}<strong>${escapeHTML(entry.new_decision)}</strong>${entry.note ? `<p>${escapeHTML(entry.note)}</p>` : ""}</li>`).join("")}</ol>` : `<p class="audit-empty">No review actions have been recorded.</p>`}</div>
      </div>
    </section>`;
}

function bindReview(sessionId) {
  const action = document.querySelector("#review-action");
  if (!action) return;
  const judgmentWrap = document.querySelector("#judgment-wrap");
  const noteRequired = document.querySelector("#note-required");
  action.addEventListener("change", () => {
    const override = action.value === "override";
    judgmentWrap.hidden = !override;
    noteRequired.textContent = override ? "(required for override)" : "(optional for acceptance)";
  });
  document.querySelector("#save-review").addEventListener("click", async () => {
    const err = document.querySelector("#review-error");
    err.textContent = "";
    const actionValue = action.value;
    const note = document.querySelector("#review-note").value;
    const judgment = document.querySelector("#review-judgment").value;
    try {
      await api(`/sessions/${encodeURIComponent(sessionId)}/review`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: actionValue, judgment: judgment || null, note }),
      });
      notify("Clinician review saved to the local audit trail.");
      renderSession(sessionId);
    } catch (error) {
      err.textContent = formatError(error);
    }
  });
}

async function renderTriage() {
  const session = await api(`/sessions/${encodeURIComponent(flowSessionId)}`);
  app.innerHTML = `
    <div class="result-top">
      <div><p class="eyebrow">04 / RISK TRIAGE ${badgeSynthetic(session)}</p><h1>Review the output</h1><p class="lede">Placeholder scores only. This display does not constitute a diagnosis or clinical recommendation.</p></div>
      <div class="button-row no-print"><button class="button secondary" id="back-biomarkers" type="button">← Biomarkers</button><a class="button accent" href="#/report/${encodeURIComponent(session.id)}">Open printable report</a></div>
    </div>
    ${resultMarkup(session, true)}
    <div class="button-row no-print" style="margin-top:24px"><a class="button secondary" href="#/sessions">Session history</a><a class="button secondary" id="start-another-session" href="#/screen">Start another session</a></div>
  `;
  document.querySelector("#back-biomarkers").addEventListener("click", () => { flowStep = 3; renderFlow(); });
  document.querySelector("#start-another-session").addEventListener("click", resetFlow);
  bindReview(session.id);
}

function resetFlow() {
  closeAudioTracks();
  flowSessionId = "";
  flowStep = 0;
  flowFeatures = null;
  flowResult = null;
}

async function renderSession(sessionId) {
  setNavigation("sessions");
  app.innerHTML = `<p class="loading">Loading session…</p>`;
  try {
    const session = await api(`/sessions/${encodeURIComponent(sessionId)}`);
    activeSession = session;
    app.innerHTML = `
      <div class="result-top">
        <div>${pageTitle("SESSION RECORD", session.patient_id, `${stamp(session.created_at)} · ${session.age} years · ${session.language} · Clinician ${session.clinician}`)}${session.synthetic ? `<span class="field-hint">Demonstration case; no patient data.</span>` : ""}</div>
        <div class="button-row no-print"><a class="button secondary" href="#/sessions">← History</a>${session.result ? `<a class="button accent" href="#/report/${encodeURIComponent(session.id)}">Export report</a>` : ""}</div>
      </div>
      <div class="session-detail-print"><p><strong>Sex:</strong> ${escapeHTML(session.sex)} &nbsp; <strong>Notes:</strong> ${escapeHTML(session.notes || "—")}</p></div>
      ${session.result ? resultMarkup(session, true) : resultMarkup(session, false)}
    `;
    document.querySelector("[data-resume]")?.addEventListener("click", () => {
      flowSessionId = session.id;
      flowStep = session.synthetic ? 3 : 1;
      flowResult = session.result;
      renderFlow();
    });
    bindReview(session.id);
  } catch (error) {
    app.innerHTML = `<div class="error-panel">Could not open session: ${escapeHTML(formatError(error))}</div><a class="button secondary" href="#/sessions">Return to history</a>`;
  }
}

async function renderHistory(search = "", sort = "newest") {
  setNavigation("sessions");
  app.innerHTML = `<p class="loading">Loading local session history…</p>`;
  try {
    const sessions = await api(`/sessions?q=${encodeURIComponent(search)}&sort=${encodeURIComponent(sort)}`);
    const records = sessions.length ? `
      <div class="table-wrap"><table class="session-table"><thead><tr><th>Compare</th><th>Patient / session</th><th>Date</th><th>Risk band</th><th>MMSE</th><th>Actions</th></tr></thead><tbody>
      ${sessions.map((session) => `<tr>
        <td><input type="checkbox" class="compare-check" value="${escapeHTML(session.id)}" aria-label="Select ${escapeHTML(session.patient_id)} for comparison"></td>
        <td><span class="session-patient">${escapeHTML(session.patient_id)}</span><br>${badgeSynthetic(session)} <span class="field-hint">${escapeHTML(session.clinician)}</span></td>
        <td class="mono">${escapeHTML(stamp(session.created_at))}</td>
        <td>${session.result ? bandMarkup(session.result.risk_band) : `<span class="muted">Not processed</span>`}</td>
        <td class="mono">${session.result ? `${score(session.result.mmse)}/30` : "—"}</td>
        <td><div class="session-actions"><a class="button secondary small" href="#/session/${encodeURIComponent(session.id)}">Open</a>${session.result ? `<a class="button secondary small" href="#/report/${encodeURIComponent(session.id)}">Export</a>` : ""}<button class="button danger small" data-delete="${escapeHTML(session.id)}" type="button">Delete</button></div></td>
      </tr>`).join("")}
      </tbody></table></div>` : `<div class="empty-state"><h3>No saved sessions</h3><p>Start a new screening or load a synthetic case to see it here.</p><a class="button accent" href="#/screen">Begin screening</a></div>`;
    app.innerHTML = `${pageTitle("LOCAL RECORDS", "Session history", "Search, review, compare, or export saved screening sessions. Records remain on this device.")}<div class="toolbar"><input id="history-search" class="toolbar-input" type="search" value="${escapeHTML(search)}" placeholder="Search patient ID or clinician" aria-label="Search sessions"><label for="history-sort" class="field-hint">Sort by</label><select id="history-sort" aria-label="Sort sessions"><option value="newest" ${sort === "newest" ? "selected" : ""}>Newest first</option><option value="oldest" ${sort === "oldest" ? "selected" : ""}>Oldest first</option><option value="risk" ${sort === "risk" ? "selected" : ""}>Risk band</option></select><button id="compare-selected" class="button secondary small" type="button" disabled>Compare selected (0)</button></div>${records}<p id="history-error" class="record-error" role="alert"></p>`;
    const searchInput = document.querySelector("#history-search");
    let searchDelay;
    searchInput.addEventListener("input", () => {
      clearTimeout(searchDelay);
      searchDelay = setTimeout(() => renderHistory(searchInput.value, document.querySelector("#history-sort").value), 220);
    });
    document.querySelector("#history-sort").addEventListener("change", (event) => renderHistory(searchInput.value, event.target.value));
    document.querySelectorAll(".compare-check").forEach((check) => check.addEventListener("change", updateCompareButton));
    document.querySelector("#compare-selected").addEventListener("click", compareSelected);
    document.querySelectorAll("[data-delete]").forEach((button) => button.addEventListener("click", async () => {
      if (!confirm("Delete this session and its locally stored audio? This cannot be undone.")) return;
      try {
        await api(`/sessions/${encodeURIComponent(button.dataset.delete)}`, { method: "DELETE" });
        notify("Session deleted.");
        renderHistory(searchInput.value, document.querySelector("#history-sort").value);
      } catch (error) {
        document.querySelector("#history-error").textContent = formatError(error);
      }
    }));
  } catch (error) {
    app.innerHTML = `<div class="error-panel">Session history could not be loaded: ${escapeHTML(formatError(error))}</div>`;
  }
}

function updateCompareButton() {
  const selected = document.querySelectorAll(".compare-check:checked").length;
  const button = document.querySelector("#compare-selected");
  button.textContent = `Compare selected (${selected})`;
  button.disabled = selected !== 2;
}

async function compareSelected() {
  const selected = [...document.querySelectorAll(".compare-check:checked")].map((check) => check.value);
  if (selected.length !== 2) return;
  try {
    await api(`/compare?first=${encodeURIComponent(selected[0])}&second=${encodeURIComponent(selected[1])}`);
    location.hash = `#/compare/${encodeURIComponent(selected[0])}/${encodeURIComponent(selected[1])}`;
  } catch (error) {
    document.querySelector("#history-error").textContent = formatError(error);
  }
}

function compareColumn(session) {
  return `<section class="compare-column">
    <p class="eyebrow">${escapeHTML(stamp(session.created_at))} ${badgeSynthetic(session)}</p>
    <h3>${escapeHTML(session.patient_id)}</h3>
    ${session.result ? `<div class="score-label">Risk probability</div><div class="compare-value">${pct(session.result.risk_probability)}</div>${bandMarkup(session.result.risk_band)}<hr class="rule"><div class="score-label">MMSE estimate</div><div class="compare-value">${score(session.result.mmse)}</div><p class="field-hint">/ 30 · placeholder estimate</p>` : `<p class="muted">No result for this session.</p>`}
    <p class="field-hint">Clinician: ${escapeHTML(session.clinician)}</p><a class="button secondary small" href="#/session/${encodeURIComponent(session.id)}">Open record</a>
  </section>`;
}

async function renderCompare(firstId, secondId) {
  setNavigation("sessions");
  app.innerHTML = `<p class="loading">Loading comparison…</p>`;
  try {
    const comparison = await api(`/compare?first=${encodeURIComponent(firstId)}&second=${encodeURIComponent(secondId)}`);
    app.innerHTML = `${pageTitle("LONGITUDINAL VIEW", "Compare sessions", "Side-by-side placeholder scores for sessions sharing the same patient ID.")}<div class="compare-controls">Patient ID: <strong>${escapeHTML(comparison.first.patient_id)}</strong> · Only same-patient sessions can be compared.</div><div class="compare-grid">${compareColumn(comparison.first)}${compareColumn(comparison.second)}</div><div class="button-row" style="margin-top:24px"><a class="button secondary" href="#/sessions">← Session history</a></div>`;
  } catch (error) {
    app.innerHTML = `<div class="error-panel">${escapeHTML(formatError(error))}</div><a class="button secondary" href="#/sessions">Return to history</a>`;
  }
}

function reportMarkup(session, report) {
  return `<article class="print-report">
    <div class="print-only"><strong>FIELDNOTE / CLINICAL SCREENING PROTOTYPE</strong></div>
    ${pageTitle("SCREENING SUMMARY / " + session.patient_id, "Session report", `${stamp(session.created_at)} · ${session.age} years · ${session.sex} · ${session.language}`)}
    ${report.demo_mode ? `<p class="demo-badge">${badgeText}</p>` : ""}
    ${badgeSynthetic(session)}
    <div class="session-detail-print"><p><strong>Clinician:</strong> ${escapeHTML(session.clinician)} &nbsp; <strong>Notes:</strong> ${escapeHTML(session.notes || "—")}</p></div>
    ${resultMarkup(session, false, true)}
    <section class="review-panel"><div class="section-heading"><div><p class="eyebrow">CLINICIAN REVIEW</p><h2>Decision and audit</h2></div></div>
      ${session.clinician_decision ? `<p><strong>${escapeHTML(session.clinician_decision.action === "accept" ? "Accepted suggestion" : "Clinician override")}:</strong> ${escapeHTML(session.clinician_decision.judgment)} · ${escapeHTML(session.clinician_decision.who)} · ${escapeHTML(stamp(session.clinician_decision.timestamp))}<br>${escapeHTML(session.clinician_decision.note || "No note recorded.")}</p>` : `<p class="muted">No clinician decision recorded.</p>`}
      ${(session.audit || []).length ? `<ul class="audit-list">${session.audit.map((entry) => `<li><span class="audit-meta">${escapeHTML(stamp(entry.timestamp))} · ${escapeHTML(entry.who)} · ${entry.action === "override" ? "Override" : "Accepted suggestion"}</span>${entry.previous_decision ? `${escapeHTML(entry.previous_decision)} → ` : ""}<strong>${escapeHTML(entry.new_decision)}</strong>${entry.note ? `<p>${escapeHTML(entry.note)}</p>` : ""}</li>`).join("")}</ul>` : ""}
    </section>
    <p class="placeholder-callout">${escapeHTML(report.disclaimer)} This report contains placeholder outputs only and must not be used as a diagnosis.</p>
    <div class="button-row no-print" style="margin-top:24px"><button class="button accent" id="print-report" type="button">Print / Save as PDF</button><a class="button secondary" href="#/session/${encodeURIComponent(session.id)}">Back to session</a></div>
  </article>`;
}

async function renderReport(sessionId) {
  setNavigation("sessions");
  app.innerHTML = `<p class="loading">Preparing printable report…</p>`;
  try {
    const report = await api(`/sessions/${encodeURIComponent(sessionId)}/report`);
    app.innerHTML = reportMarkup(report.session, report);
    document.querySelector("#print-report").addEventListener("click", () => window.print());
  } catch (error) {
    app.innerHTML = `<div class="error-panel">Report unavailable: ${escapeHTML(formatError(error))}</div><a class="button secondary" href="#/sessions">Return to history</a>`;
  }
}

function renderAbout() {
  setNavigation("about");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / METHOD", "A screening pipeline", "This prototype reflects the planned workflow only; model training and feature extraction are not present.")}
    <hr class="rule">
    <div class="info-row"><span class="info-index">01</span><div><h3>Multimodal input</h3><p>A visual Cookie Theft prompt is paired with a spoken description captured as audio. Session intake records contextual information supplied by the clinician.</p></div></div>
    <div class="info-row"><span class="info-index">02</span><div><h3>Preprocessing</h3><p>The planned system includes preprocessing before feature generation. This prototype stores recordings locally but does not transcribe speech or process audio.</p></div></div>
    <div class="info-row"><span class="info-index">03</span><div><h3>Dual modeling</h3><p>The project plan describes dual modeling over acoustic and linguistic biomarkers. A deterministic stub is active here; no trained model is loaded.</p></div></div>
    <div class="info-row"><span class="info-index">04</span><div><h3>Multi-task output and SHAP</h3><p>The planned outputs include a risk probability and MMSE estimate with a SHAP-style contribution view. Displayed values and contributions are placeholders, not computed explanations.</p></div></div>
    <div class="placeholder-callout">The only current inference backend is a deterministic demonstration stub. No accuracy or clinical performance is claimed.</div>
  </article>`;
}

function renderLimitations() {
  setNavigation("limitations");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / LIMITATIONS", "Scope and limitations", "The following constraints should guide interpretation and future validation.")}
    <hr class="rule">
    <div class="info-row"><span class="info-index">COHORT</span><div><h3>Limited dataset context</h3><p>ADReSS is a small English-language cohort (~156 subjects) describing a Western 1970s kitchen scene, so it may not generalize to non-English speakers.</p></div></div>
    <div class="info-row"><span class="info-index">AUDIO</span><div><h3>Hand-crafted features</h3><p>Hand-crafted features miss fine-grained temporal rhythm in raw audio. Feature extraction is not implemented in this prototype.</p></div></div>
    <div class="info-row"><span class="info-index">USE</span><div><h3>Screening only</h3><p>The tool supports screening only; final medical decisions stay with the clinician. The displayed outputs are placeholders, not a diagnosis.</p></div></div>
    <div class="info-row"><span class="info-index">LOCAL</span><div><h3>Data handling</h3><p>Session records and audio are stored locally in this prototype. Use pseudonyms and avoid real patient data during demonstration.</p></div></div>
  </article>`;
}

function renderRoadmap() {
  setNavigation("roadmap");
  app.innerHTML = `<article class="editorial-page">
    ${pageTitle("REFERENCE / ROADMAP", "Development sequence", "A staged plan; future work depends on data access, implementation, and validation.")}
    <hr class="rule">
    <div class="info-row"><span class="info-index">V1</span><div><h3>Tabular biomarkers + SHAP</h3><p>Establish tabular biomarker inputs and interpretable model output. In this shell, both extraction and inference remain explicitly stubbed.</p></div></div>
    <div class="info-row"><span class="info-index">V2</span><div><h3>Raw-audio foundation models</h3><p>Explore raw-audio foundation models as a subsequent development stage.</p></div></div>
    <div class="info-row"><span class="info-index">V3</span><div><h3>Multilingual regional screening</h3><p>Explore multilingual regional screening and mobile deployment.</p></div></div>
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
    <section class="settings-section"><div><h3>Clear local data</h3><p>Delete all saved sessions, audio recordings, and audit history from this device. This cannot be undone.</p></div><button id="clear-data" class="button danger" type="button">Clear all local data</button></section>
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
  if (!confirm("Permanently delete all local sessions, saved audio, and review audit history?")) return;
  const phrase = prompt('Type "CLEAR ALL LOCAL DATA" to confirm.');
  if (phrase === null) return;
  try {
    const result = await api("/data", { method: "DELETE", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ confirmation: phrase }) });
    notify(`${result.sessions_deleted} session(s) cleared from this device.`);
    resetFlow();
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
  if (audioRecorder && audioRecorder.state !== "inactive") audioRecorder.stop();
  if (audioStream && (!audioRecorder || audioRecorder.state === "inactive")) closeAudioTracks();
  const parts = route();
  const name = parts[0] || "screen";
  if (name === "screen" && (parts.length === 0 || parts.length === 1)) {
    if (flowSessionId && flowStep > 0) renderFlow();
    else renderIntake();
  } else if (name === "sessions" && parts.length === 1) renderHistory();
  else if (name === "session" && parts.length === 2) renderSession(parts[1]);
  else if (name === "compare" && parts.length === 3) renderCompare(parts[1], parts[2]);
  else if (name === "report" && parts.length === 2) renderReport(parts[1]);
  else if (name === "about" && parts.length === 1) renderAbout();
  else if (name === "limitations" && parts.length === 1) renderLimitations();
  else if (name === "roadmap" && parts.length === 1) renderRoadmap();
  else if (name === "settings" && parts.length === 1) renderSettings();
  else renderNotFound();
}

document.querySelector("#theme-quick").addEventListener("click", () => {
  const next = (localStorage.getItem("cog-theme") || "light") === "light" ? "dark" : "light";
  localStorage.setItem("cog-theme", next);
  applyPreferences();
});
document.addEventListener("click", (event) => {
  const link = event.target.closest('a[href="#/screen"]');
  if (!link || !flowSessionId) return;
  if (audioRecorder && audioRecorder.state !== "inactive") {
    event.preventDefault();
    notify("Stop the recording before leaving this step.");
    return;
  }
  resetFlow();
  if (location.hash === "#/screen") {
    event.preventDefault();
    renderIntake();
  }
});
window.addEventListener("hashchange", renderRoute);
window.addEventListener("beforeunload", () => {
  closeAudioTracks();
  if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
});
applyPreferences();
(async () => {
  await loadConfig();
  renderRoute();
})();
