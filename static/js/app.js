/* Pneumonia CAD v2 — Interactive Dashboard Controller */
let latestScreeningPayload = null;
let selectedFile = null;

// Sidebar tab navigation
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = document.getElementById(btn.dataset.tab);
    if (target) target.classList.add("active");
  });
});

// Grad-CAM++ toggle & opacity slider
const gradcamToggle = document.getElementById("gradcam-toggle");
const gradcamOpacity = document.getElementById("gradcam-opacity");
const opacityVal = document.getElementById("opacity-val");
const gradcamOverlay = document.getElementById("gradcam-overlay");

function syncGradcamVisibility() {
  if (!gradcamOverlay.src) return;
  gradcamOverlay.style.display = gradcamToggle.checked ? "block" : "none";
  const pct = Number(gradcamOpacity.value);
  opacityVal.textContent = `${pct}%`;
  gradcamOverlay.style.opacity = String(pct / 100);
}

gradcamToggle.addEventListener("change", syncGradcamVisibility);
gradcamOpacity.addEventListener("input", syncGradcamVisibility);

// Drag & Drop + File Input
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("cxr-file");
const xrayPreview = document.getElementById("xray-preview");
const viewerPlaceholder = document.getElementById("viewer-placeholder");
const imageMeta = document.getElementById("image-meta");

function handleSelectedFile(file) {
  if (!file) return;
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    xrayPreview.src = e.target.result;
    xrayPreview.style.display = "block";
    viewerPlaceholder.style.display = "none";
    gradcamOverlay.style.display = "none";
    imageMeta.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  };
  reader.readAsDataURL(file);
}

fileInput.addEventListener("change", (e) => handleSelectedFile(e.target.files[0]));
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleSelectedFile(e.dataTransfer.files[0]);
});

// Render screening payload into probability bars & triage box
function renderScreeningResult(payload) {
  latestScreeningPayload = payload;
  const probs = payload.probabilities || {};
  const pBact = (probs["Pneumonia-Bacterial"] || 0) * 100;
  const pViral = (probs["Pneumonia-Viral"] || 0) * 100;
  const pNorm = (probs["Normal"] || 0) * 100;

  document.getElementById("prob-bact-val").textContent = `${pBact.toFixed(1)}%`;
  document.getElementById("prob-bact-bar").style.width = `${pBact.toFixed(1)}%`;
  document.getElementById("prob-viral-val").textContent = `${pViral.toFixed(1)}%`;
  document.getElementById("prob-viral-bar").style.width = `${pViral.toFixed(1)}%`;
  document.getElementById("prob-norm-val").textContent = `${pNorm.toFixed(1)}%`;
  document.getElementById("prob-norm-bar").style.width = `${pNorm.toFixed(1)}%`;

  const triageBox = document.getElementById("triage-box");
  const triageText = document.getElementById("triage-text");
  const triageBadge = document.getElementById("triage-badge");
  triageBox.className = payload.high_sensitivity_flag ? "triage-box flag-high" : "triage-box flag-low";
  triageText.innerHTML = `<strong>${payload.screening_status}</strong>`;
  triageBadge.textContent = payload.high_sensitivity_flag ? "RECALL-PRIORITIZED FLAG" : "BELOW SCREENING THRESHOLD";
  document.getElementById("guidance-text").textContent = payload.recommended_next_step || "";

  if (payload.gradcam_overlay_base64_png) {
    gradcamOverlay.src = `data:image/png;base64,${payload.gradcam_overlay_base64_png}`;
    syncGradcamVisibility();
  }
}

// Live Analyze button
document.getElementById("btn-analyze").addEventListener("click", async () => {
  const btn = document.getElementById("btn-analyze");
  const fileToSend = selectedFile || (fileInput.files && fileInput.files[0]) || null;
  if (!fileToSend) {
    alert("Please upload a chest X-ray image first using the highlighted Upload button.");
    return;
  }
  const formData = new FormData();
  formData.append("file", fileToSend, fileToSend.name || "xray.jpg");
  formData.append("model", document.getElementById("model-select").value);

  const origLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Analyzing Chest X-Ray...";
  try {
    const res = await fetch("/api/predict", { method: "POST", body: formData });
    let data = {};
    try { data = await res.json(); } catch (_) { data = { error: `Server returned HTTP ${res.status}` }; }
    if (!res.ok) {
      document.getElementById("triage-box").className = "triage-box flag-high";
      document.getElementById("triage-text").innerHTML = `<strong>Analysis error:</strong> ${data.error || "Prediction failed."}`;
      document.getElementById("triage-badge").textContent = `HTTP ${res.status}`;
      return;
    }
    renderScreeningResult(data);
  } catch (err) {
    document.getElementById("triage-box").className = "triage-box flag-high";
    document.getElementById("triage-text").innerHTML = `<strong>Connection error:</strong> ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = origLabel;
  }
});

// Demo Preview button (lets user inspect full workflow & email dry-run before GPU weights exist)
document.getElementById("btn-demo").addEventListener("click", async () => {
  const modelKey = document.getElementById("model-select").value;
  const res = await fetch(`/api/demo-sample?model=${encodeURIComponent(modelKey)}`);
  const data = await res.json();
  if (data.demo_xray_base64_png) {
    xrayPreview.src = `data:image/png;base64,${data.demo_xray_base64_png}`;
    xrayPreview.style.display = "block";
    viewerPlaceholder.style.display = "none";
    imageMeta.textContent = "Synthetic Demo Radiograph (For UI & Email Dry-Run Testing Only)";
  }
  renderScreeningResult(data);
});

// Opt-in Constrained Email Form
document.getElementById("email-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("email-status");
  if (!latestScreeningPayload) {
    statusEl.className = "status-msg err";
    statusEl.textContent = "Run an X-ray analysis (or Demo Preview) before sending a summary email.";
    return;
  }
  const body = {
    recipient_email: document.getElementById("recipient-email").value.trim(),
    case_tag: document.getElementById("case-tag").value.trim(),
    safety_acknowledged: document.getElementById("safety-ack").checked,
    screening_payload: latestScreeningPayload,
  };
  const res = await fetch("/api/notify-email", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    statusEl.className = "status-msg err";
    statusEl.textContent = data.error || "Email request blocked.";
    return;
  }
  statusEl.className = "status-msg ok";
  statusEl.textContent =
    data.status === "dry_run_validated"
      ? `Dry-run validated for ${data.to} (set SMTP_* env vars to dispatch live email).`
      : `Research summary sent to ${data.to}.`;
});

// Load Health & Original vs. Upgraded Comparison on startup
async function initDashboard() {
  const MODEL_LABELS = {
    densenet121: "DenseNet121 (Active Best Model — v2)",
    efficientnetv2s: "EfficientNetV2-S (Upgraded v2)",
    resnet50: "ResNet50 (Baseline v2)",
    mobilenetv2: "MobileNetV2 (Lightweight v2)",
  };
  try {
    const hRes = await fetch("/api/health");
    const health = await hRes.json();
    const pill = document.getElementById("api-status-pill");
    const loaded = health.loaded_models || [];
    pill.textContent = loaded.length > 0 ? `${loaded.length} Trained Model Loaded` : "Demo Mode Ready (No Weights Found)";

    const selectEl = document.getElementById("model-select");
    if (loaded.length > 0) {
      selectEl.innerHTML = loaded
        .map((k) => `<option value="${k}">${MODEL_LABELS[k] || k}</option>`)
        .join("");
    }
    const syncThresholdLabel = () => {
      const thr = (health.model_thresholds || {})[selectEl.value] ?? health.default_screening_threshold ?? 0.10;
      const topThr = document.getElementById("topbar-threshold");
      if (topThr) topThr.textContent = `${Number(thr).toFixed(2)} (Recall-Prioritized)`;
      const badge = document.getElementById("triage-badge");
      if (badge && !latestScreeningPayload) badge.textContent = `RECALL-PRIORITIZED THRESHOLD ${Number(thr).toFixed(2)}`;
    };
    selectEl.addEventListener("change", syncThresholdLabel);
    syncThresholdLabel();
  } catch (_) {}

  try {
    const cRes = await fetch("/api/comparison");
    const comp = await cRes.json();
    const rows = [];
    for (const [name, m] of Object.entries(comp.original_thesis_2025 || {})) {
      rows.push(`<tr>
        <td>Original Thesis (2025)</td>
        <td>${name}</td>
        <td class="num">${m.n_samples}</td>
        <td class="num">${(m.accuracy * 100).toFixed(2)}% [${(m.accuracy_ci95[0]*100).toFixed(1)}%, ${(m.accuracy_ci95[1]*100).toFixed(1)}%]</td>
        <td class="num">${m.macro_f1.toFixed(4)}</td>
        <td class="num">${(m.binary_pneumonia_sensitivity * 100).toFixed(1)}%</td>
      </tr>`);
    }
    const upgraded = comp.upgraded_v2 || {};
    if (Object.keys(upgraded).length === 0) {
      rows.push(`<tr><td colspan="6" style="color:var(--slate-600); text-align:center;">
        Upgraded v2 metrics pending GPU run — execute <code>notebooks/train_and_evaluate_colab_kaggle.ipynb</code> to populate <code>results/upgraded_metrics.json</code>.
      </td></tr>`);
    } else {
      for (const [name, m] of Object.entries(upgraded)) {
        const badgeEl = document.getElementById(`status-${name}`);
        if (badgeEl) badgeEl.textContent = "Trained & Evaluated";
        rows.push(`<tr>
          <td><strong>Upgraded v2</strong></td>
          <td><strong>${name}</strong></td>
          <td class="num">${m.n_samples}</td>
          <td class="num">${(m.accuracy * 100).toFixed(2)}% [${(m.accuracy_ci95[0]*100).toFixed(1)}%, ${(m.accuracy_ci95[1]*100).toFixed(1)}%]</td>
          <td class="num">${m.macro_f1.toFixed(4)}</td>
          <td class="num">${(m.binary_pneumonia_sensitivity * 100).toFixed(1)}%</td>
        </tr>`);
      }
    }
    document.getElementById("comparison-table-container").innerHTML = `
      <table>
        <thead>
          <tr><th>Track</th><th>Model</th><th class="num">Test N</th><th class="num">Accuracy (95% CI)</th><th class="num">Macro F1</th><th class="num">Pneumonia Sensitivity</th></tr>
        </thead>
        <tbody>${rows.join("")}</tbody>
      </table>`;
  } catch (_) {}
}

initDashboard();
