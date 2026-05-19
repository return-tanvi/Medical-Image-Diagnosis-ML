/**
 * MediScan AI — Frontend Logic
 * Handles: file upload, API calls, result rendering, history, report generation
 * Per FRD: image upload, CDS display, report generation
 * Per SRS: fast UI feedback <5s
 */

const API_BASE = "http://localhost:5000/api";

// ── State ──
let currentFile = null;
let currentResult = null;

// ── DOM References ──
const $ = (id) => document.getElementById(id);

const dropZone       = $("drop-zone");
const fileInput      = $("file-input");
const browseBtn      = $("browse-btn");
const changeImgBtn   = $("change-image-btn");
const dropzoneContent = $("dropzone-content");
const dropzonePreview = $("dropzone-preview");
const previewImg     = $("preview-img");
const fileInfo       = $("file-info");
const fileName       = $("file-name");
const fileSize       = $("file-size");
const fileType       = $("file-type");
const analyzeBtn     = $("analyze-btn");
const btnText        = $("btn-text");
const btnLoader      = $("btn-loader");
const resultsEmpty   = $("results-empty");
const resultsContent = $("results-content");
const diagnosisHeader = $("diagnosis-header");
const diagnosisBadge = $("diagnosis-badge");
const diagnosisIcon  = $("diagnosis-icon");
const diagnosisName  = $("diagnosis-name");
const confidenceVal  = $("confidence-value");
const confidenceBar  = $("confidence-bar");
const probBars       = $("prob-bars");
const heatmapSection = $("heatmap-section");
const heatmapImg     = $("heatmap-img");
const cdsCard        = $("cds-card");
const cdsFinding     = $("cds-finding");
const cdsRec         = $("cds-recommendation");
const cdsUrgency     = $("cds-urgency");
const cdsIcd         = $("cds-icd");
const cdsFollowup    = $("cds-followup");
const cdsDisc        = $("cds-disclaimer");
const metaTime       = $("meta-time");
const metaMode       = $("meta-mode");
const reportBtn      = $("report-btn");
const statusDot      = $("status-dot");
const statusLabel    = $("status-label");
const historyEmpty   = $("history-empty");
const historyTable   = $("history-table");
const historyBody    = $("history-body");
const refreshHistBtn = $("refresh-history-btn");
const clearHistBtn   = $("clear-history-btn");
const toast          = $("toast");

// ─────────────────────────────────────────────
// API Health Check
// ─────────────────────────────────────────────
async function checkApiStatus() {
  try {
    const r = await fetch(`${API_BASE}/status`, { signal: AbortSignal.timeout(3000) });
    const d = await r.json();
    if (d.model_loaded) {
      statusDot.className = "status-dot online";
      statusLabel.textContent = "Model Ready";
    } else {
      statusDot.className = "status-dot demo";
      statusLabel.textContent = "Demo Mode";
    }
  } catch {
    statusDot.className = "status-dot offline";
    statusLabel.textContent = "Server Offline";
  }
}

// ─────────────────────────────────────────────
// File Handling
// ─────────────────────────────────────────────
browseBtn.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("click", (e) => {
  if (e.target === dropZone || e.target.closest(".dropzone-content")) {
    fileInput.click();
  }
});

changeImgBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files[0]) handleFile(e.target.files[0]);
});

// Drag and drop
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) handleFile(f);
  else showToast("Please upload an image file (JPG or PNG)", "error");
});

function handleFile(file) {
  currentFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    dropzoneContent.style.display = "none";
    dropzonePreview.style.display = "block";
  };
  reader.readAsDataURL(file);

  // Show file info
  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);
  fileType.textContent = file.type || "image/jpeg";
  fileInfo.style.display = "flex";

  analyzeBtn.disabled = false;
  showToast("Image loaded. Click Analyze to start.", "info");
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// ─────────────────────────────────────────────
// Analysis
// ─────────────────────────────────────────────
analyzeBtn.addEventListener("click", runAnalysis);

async function runAnalysis() {
  if (!currentFile) return;

  // Loading state
  btnText.style.display = "none";
  btnLoader.style.display = "flex";
  analyzeBtn.disabled = true;

  // Clear previous results
  resultsEmpty.style.display = "none";
  resultsContent.style.display = "none";

  try {
    const formData = new FormData();
    formData.append("image", currentFile);

    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body: formData,
      signal: AbortSignal.timeout(30000)
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || "Server error");
    }

    const data = await response.json();
    currentResult = data;
    renderResults(data);
    loadHistory();
    showToast("Analysis complete!", "success");

  } catch (err) {
    console.error("Analysis error:", err);
    showToast(`Error: ${err.message}`, "error");
    resultsEmpty.style.display = "flex";
  } finally {
    btnText.style.display = "flex";
    btnLoader.style.display = "none";
    analyzeBtn.disabled = false;
  }
}

// ─────────────────────────────────────────────
// Result Rendering
// ─────────────────────────────────────────────
function renderResults(data) {
  const { prediction, clinical_decision_support: cds, heatmap, inference_time_seconds, mode, timestamp } = data;
  const label    = prediction.label;
  const conf     = prediction.confidence;
  const allProbs = prediction.all_probabilities;

  resultsContent.style.display = "block";

  // ── Diagnosis Badge ──
  const colorMap = {
    "Normal":    { cls: "diag-normal",    icon: "✓", color: "#34d399" },
    "Pneumonia": { cls: "diag-pneumonia", icon: "⚠", color: "#fbbf24" },
    "Tumor":     { cls: "diag-tumor",     icon: "!", color: "#f87171" }
  };
  const c = colorMap[label] || colorMap["Normal"];

  diagnosisIcon.textContent = c.icon;
  diagnosisIcon.className = `diagnosis-icon ${c.cls}`;
  diagnosisName.textContent = label;
  diagnosisName.style.color = c.color;

  // ── Confidence ──
  confidenceVal.textContent = `${conf}%`;
  setTimeout(() => {
    confidenceBar.style.width = `${conf}%`;
  }, 50);

  // ── Probability Bars ──
  const probColors = {
    "Normal":    "linear-gradient(90deg, #059669, #34d399)",
    "Pneumonia": "linear-gradient(90deg, #d97706, #fbbf24)",
    "Tumor":     "linear-gradient(90deg, #dc2626, #f87171)"
  };
  probBars.innerHTML = "";
  Object.entries(allProbs)
    .sort((a, b) => b[1] - a[1])
    .forEach(([cls, prob]) => {
      const item = document.createElement("div");
      item.className = "prob-item";
      item.innerHTML = `
        <span class="prob-label">${cls}</span>
        <div class="prob-bar-wrap">
          <div class="prob-bar-fill" style="width:0%; background:${probColors[cls] || 'var(--grad-primary)'}"></div>
        </div>
        <span class="prob-value">${prob}%</span>
      `;
      probBars.appendChild(item);
      setTimeout(() => {
        item.querySelector(".prob-bar-fill").style.width = `${prob}%`;
      }, 80);
    });

  // ── Heatmap ──
  if (heatmap) {
    heatmapImg.src = heatmap;
    heatmapSection.style.display = "block";
  } else {
    heatmapSection.style.display = "none";
  }

  // ── CDS ──
  cdsFinding.textContent       = cds.finding;
  cdsRec.textContent           = cds.recommendation;
  cdsIcd.textContent           = cds.icd_code || "—";
  cdsFollowup.textContent      = cds.follow_up;
  cdsDisc.textContent          = cds.disclaimer;

  const urgency = (cds.urgency || "routine").toLowerCase();
  cdsUrgency.textContent  = `${cds.urgency} · ${cds.confidence_level} confidence`;
  cdsUrgency.className    = `cds-val urgency-badge urgency-${urgency}`;

  // ── Meta ──
  metaTime.textContent = `Inference: ${inference_time_seconds}s`;
  metaMode.textContent = mode === "production" ? "Production Model" : "Demo Mode";

  // Scroll to results
  resultsContent.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ─────────────────────────────────────────────
// Report Generation (FRD: automatic report creation)
// ─────────────────────────────────────────────
reportBtn.addEventListener("click", downloadReport);

function downloadReport() {
  if (!currentResult) return;

  const { prediction, clinical_decision_support: cds, timestamp, filename, inference_time_seconds, mode } = currentResult;

  const report = `
MEDISCAN AI — DIAGNOSTIC REPORT
================================
Generated: ${new Date(timestamp).toLocaleString()}
File: ${filename}
Mode: ${mode}

DIAGNOSTIC RESULT
─────────────────
Primary Diagnosis : ${prediction.label}
Confidence        : ${prediction.confidence}%
Inference Time    : ${inference_time_seconds}s

CLASS PROBABILITIES
───────────────────
${Object.entries(prediction.all_probabilities)
  .sort((a, b) => b[1] - a[1])
  .map(([cls, prob]) => `${cls.padEnd(15)} ${prob}%`)
  .join("\n")}

CLINICAL DECISION SUPPORT
──────────────────────────
Finding         : ${cds.finding}
Recommendation  : ${cds.recommendation}
Urgency         : ${cds.urgency}
Confidence Level: ${cds.confidence_level}
ICD-10 Code     : ${cds.icd_code}
Follow-up       : ${cds.follow_up}

─────────────────────────────────────────────
DISCLAIMER
${cds.disclaimer}

This report was generated by MediScan AI (CNN-based Medical Image Diagnosis System).
Built per BRD / FRD / SRS / Design Document specifications.
`.trim();

  const blob = new Blob([report], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `MediScan_Report_${currentResult.id}_${prediction.label}.txt`;
  a.click();
  URL.revokeObjectURL(url);
  showToast("Report downloaded!", "success");
}

// ─────────────────────────────────────────────
// History
// ─────────────────────────────────────────────
async function loadHistory() {
  try {
    const r = await fetch(`${API_BASE}/history`);
    const d = await r.json();
    renderHistory(d.history);
  } catch {
    // Server might be offline; silently fail
  }
}

function renderHistory(history) {
  if (!history || history.length === 0) {
    historyEmpty.style.display = "flex";
    historyTable.style.display = "none";
    return;
  }

  historyEmpty.style.display = "none";
  historyTable.style.display = "table";

  const diagColors = {
    "Normal":    "#34d399",
    "Pneumonia": "#fbbf24",
    "Tumor":     "#f87171"
  };

  historyBody.innerHTML = [...history].reverse().map(row => `
    <tr>
      <td>${row.id}</td>
      <td>${new Date(row.timestamp).toLocaleString()}</td>
      <td title="${row.filename}">${truncate(row.filename, 22)}</td>
      <td style="color:${diagColors[row.diagnosis] || 'inherit'}; font-weight:600">${row.diagnosis}</td>
      <td>${row.confidence}%</td>
      <td>${row.inference_time}</td>
    </tr>
  `).join("");
}

function truncate(str, n) {
  return str.length > n ? str.slice(0, n - 1) + "…" : str;
}

refreshHistBtn.addEventListener("click", () => {
  loadHistory();
  showToast("History refreshed", "info");
});

clearHistBtn.addEventListener("click", async () => {
  if (!confirm("Clear all diagnosis history?")) return;
  try {
    await fetch(`${API_BASE}/history`, { method: "DELETE" });
    renderHistory([]);
    showToast("History cleared", "info");
  } catch {
    showToast("Could not clear history (server offline?)", "error");
  }
});

// ─────────────────────────────────────────────
// Toast
// ─────────────────────────────────────────────
let toastTimer = null;

function showToast(msg, type = "info") {
  toast.textContent = msg;
  toast.className = `toast ${type} show`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.className = "toast";
  }, 3500);
}

// ─────────────────────────────────────────────
// Nav active state on scroll
// ─────────────────────────────────────────────
const sections = [
  { id: "upload-section",  link: "nav-upload" },
  { id: "history-section", link: "nav-history" },
  { id: "about-section",   link: "nav-about" },
];

const observer = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      const nav = sections.find(s => s.id === entry.target.id);
      if (nav) {
        document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
        $(nav.link).classList.add("active");
      }
    }
  });
}, { threshold: 0.4 });

sections.forEach(s => {
  const el = $(s.id);
  if (el) observer.observe(el);
});

// ─────────────────────────────────────────────
// Init
// ─────────────────────────────────────────────
(async function init() {
  await checkApiStatus();
  await loadHistory();
  // Re-check status every 30s
  setInterval(checkApiStatus, 30000);
})();
