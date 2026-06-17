/* ================================================
   JST Perceptron — App Controller
   UI interactions, visualizations, and event handling
   ================================================ */

// ---- Globals ----
let perceptron = null;
let dataset = [];
let errorChart = null;

// ---- DOM Elements ----
const els = {
  // Config
  learningRate: document.getElementById("learning-rate"),
  threshold: document.getElementById("threshold"),
  maxEpoch: document.getElementById("max-epoch"),
  initW1: document.getElementById("init-w1"),
  initW2: document.getElementById("init-w2"),
  initBias: document.getElementById("init-bias"),

  // Dataset
  loadOR: document.getElementById("load-or"),
  loadAND: document.getElementById("load-and"),
  loadNAND: document.getElementById("load-nand"),
  inputX1: document.getElementById("input-x1"),
  inputX2: document.getElementById("input-x2"),
  inputTarget: document.getElementById("input-target"),
  addData: document.getElementById("add-data"),
  datasetBody: document.getElementById("dataset-body"),
  clearData: document.getElementById("clear-data"),

  // Network
  networkCanvas: document.getElementById("network-canvas"),
  w1Display: document.getElementById("w1-display"),
  w2Display: document.getElementById("w2-display"),
  biasDisplay: document.getElementById("bias-display"),

  // Training
  trainBtn: document.getElementById("train-btn"),
  resetBtn: document.getElementById("reset-btn"),
  trainingStatus: document.getElementById("training-status"),
  epochDisplay: document.getElementById("epoch-display"),
  errorDisplay: document.getElementById("error-display"),
  convergenceDisplay: document.getElementById("convergence-display"),

  // Results
  resultsContainer: document.getElementById("results-container"),
  errorChartCanvas: document.getElementById("error-chart"),
  iterationSection: document.getElementById("iteration-section"),
  iterationBody: document.getElementById("iteration-body"),

  // Testing
  testX1: document.getElementById("test-x1"),
  testX2: document.getElementById("test-x2"),
  predictBtn: document.getElementById("predict-btn"),
  resultBox: document.getElementById("result-box"),
  resultValue: document.getElementById("result-value"),
  resultDetail: document.getElementById("result-detail"),
};

// ================================================
// Dataset Management
// ================================================

/** OR Gate — dataset bawaan */
const OR_GATE = [
  { inputs: [-1, -1], target: -1 },
  { inputs: [-1, 1], target: 1 },
  { inputs: [1, -1], target: 1 },
  { inputs: [1, 1], target: 1 },
];

/** AND Gate — dataset bawaan */
const AND_GATE = [
  { inputs: [-1, -1], target: -1 },
  { inputs: [-1, 1], target: -1 },
  { inputs: [1, -1], target: -1 },
  { inputs: [1, 1], target: 1 },
];

/** NAND Gate — dataset bawaan */
const NAND_GATE = [
  { inputs: [-1, -1], target: 1 },
  { inputs: [-1, 1], target: 1 },
  { inputs: [1, -1], target: 1 },
  { inputs: [1, 1], target: -1 },
];

/** Load dataset preset */
function loadPreset(data) {
  dataset = data.map((d) => ({ inputs: [...d.inputs], target: d.target }));
  renderDatasetTable();
}

/** Tambah data point manual */
function addDataPoint() {
  const x1 = parseFloat(els.inputX1.value);
  const x2 = parseFloat(els.inputX2.value);
  const target = parseInt(els.inputTarget.value);

  if (isNaN(x1) || isNaN(x2) || isNaN(target)) {
    alert("Masukkan nilai yang valid!");
    return;
  }
  if (target !== -1 && target !== 0 && target !== 1) {
    alert("Target harus -1, 0, atau 1!");
    return;
  }

  dataset.push({ inputs: [x1, x2], target });
  renderDatasetTable();

  // Reset input fields
  els.inputX1.value = "0";
  els.inputX2.value = "0";
  els.inputTarget.value = "0";
  els.inputX1.focus();
}

/** Hapus satu data point */
function removeDataPoint(index) {
  dataset.splice(index, 1);
  renderDatasetTable();
}

/** Render tabel dataset */
function renderDatasetTable() {
  els.datasetBody.innerHTML = "";

  if (dataset.length === 0) {
    els.datasetBody.innerHTML =
      '<tr><td colspan="5" class="empty-message">Belum ada data. Load preset atau tambahkan data manual.</td></tr>';
    return;
  }

  dataset.forEach((data, i) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${i + 1}</td>
      <td>${data.inputs[0]}</td>
      <td>${data.inputs[1]}</td>
      <td>${data.target}</td>
      <td><button class="btn btn-danger btn-sm" onclick="removeDataPoint(${i})">✕</button></td>
    `;
    els.datasetBody.appendChild(tr);
  });
}

// ================================================
// Network Diagram Visualization (Canvas)
// ================================================

/**
 * Gambar diagram arsitektur Perceptron
 * @param {number[]|null} weights - Bobot saat ini
 * @param {number|null} bias - Bias saat ini
 * @param {number|null} highlightOutput - Output untuk highlight warna
 */
function drawNetwork(weights, bias, highlightOutput) {
  const canvas = els.networkCanvas;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;
  ctx.clearRect(0, 0, w, h);

  // Node positions
  const inputNodes = [
    { x: w * 0.12, y: h * 0.3, label: "X₁" },
    { x: w * 0.12, y: h * 0.7, label: "X₂" },
  ];
  const biasNode = { x: w * 0.35, y: h * 0.88, label: "Bias" };
  const sumNode = { x: w * 0.5, y: h * 0.5, label: "Σ" };
  const actNode = { x: w * 0.7, y: h * 0.5, label: "f(x)" };
  const outputNode = { x: w * 0.88, y: h * 0.5, label: "Y" };

  const nodeR = Math.min(28, w * 0.04);

  // -- Helper: draw a connection line with label --
  function drawConn(from, to, label, color) {
    color = color || "#6366f1";
    ctx.beginPath();
    ctx.moveTo(from.x + nodeR, from.y);
    ctx.lineTo(to.x - nodeR, to.y);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();

    if (label) {
      const mx = (from.x + to.x) / 2;
      const my = (from.y + to.y) / 2 - 10;
      ctx.font = `500 ${Math.max(10, w * 0.014)}px "JetBrains Mono", monospace`;
      ctx.fillStyle = "#22d3ee";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, mx, my);
    }
  }

  // -- Helper: draw a node circle --
  function drawNode(node, strokeColor, fillColor) {
    strokeColor = strokeColor || "#6366f1";
    fillColor = fillColor || "rgba(99, 102, 241, 0.15)";

    // Outer glow
    ctx.beginPath();
    ctx.arc(node.x, node.y, nodeR + 5, 0, Math.PI * 2);
    ctx.fillStyle = strokeColor.replace(")", ", 0.12)").replace("rgb", "rgba");
    ctx.fill();

    // Main circle
    ctx.beginPath();
    ctx.arc(node.x, node.y, nodeR, 0, Math.PI * 2);
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Label
    ctx.font = `600 ${Math.max(11, w * 0.016)}px "Inter", sans-serif`;
    ctx.fillStyle = "#e2e8f0";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(node.label, node.x, node.y);
  }

  // Build weight labels
  const w1Lbl = weights ? `w₁=${weights[0]}` : "w₁";
  const w2Lbl = weights ? `w₂=${weights[1]}` : "w₂";
  const bLbl = bias != null ? `b=${bias}` : "b";

  // Draw connections
  drawConn(inputNodes[0], sumNode, w1Lbl, "#6366f1");
  drawConn(inputNodes[1], sumNode, w2Lbl, "#6366f1");
  drawConn(biasNode, sumNode, bLbl, "#8b5cf6");
  drawConn(sumNode, actNode, null, "#a855f7");
  drawConn(actNode, outputNode, null, "#22d3ee");

  // Draw nodes
  inputNodes.forEach((n) => drawNode(n, "#6366f1", "rgba(99,102,241,0.15)"));
  drawNode(biasNode, "#8b5cf6", "rgba(139,92,246,0.15)");
  drawNode(sumNode, "#a855f7", "rgba(168,85,247,0.15)");
  drawNode(actNode, "#f59e0b", "rgba(245,158,11,0.15)");

  // Output node — color depends on prediction
  let outStroke = "#22d3ee";
  let outFill = "rgba(34,211,238,0.15)";
  if (highlightOutput != null) {
    outStroke = highlightOutput === 1 ? "#22c55e" : "#ef4444";
    outFill =
      highlightOutput === 1
        ? "rgba(34,197,94,0.15)"
        : "rgba(239,68,68,0.15)";
  }
  drawNode(outputNode, outStroke, outFill);

  // Layer labels at the bottom
  ctx.font = `400 ${Math.max(9, w * 0.012)}px "Inter", sans-serif`;
  ctx.fillStyle = "#64748b";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const labelY = h - 15;
  ctx.fillText("Input Layer", w * 0.12, labelY);
  ctx.fillText("Σ (net)", w * 0.5, labelY);
  ctx.fillText("Step Func", w * 0.7, labelY);
  ctx.fillText("Output", w * 0.88, labelY);
}

/** Update tampilan bobot di bawah diagram */
function updateWeightDisplay() {
  if (!perceptron) return;
  const { weights, bias } = perceptron.getWeights();
  els.w1Display.textContent = weights[0].toFixed(4);
  els.w2Display.textContent = weights[1].toFixed(4);
  els.biasDisplay.textContent = bias.toFixed(4);
}

// ================================================
// Training
// ================================================

function startTraining() {
  if (dataset.length === 0) {
    alert(
      "Dataset kosong! Silakan load preset OR Gate atau tambahkan data terlebih dahulu."
    );
    return;
  }

  const lr = parseFloat(els.learningRate.value);
  const threshold = parseFloat(els.threshold.value);
  const maxEpoch = parseInt(els.maxEpoch.value);

  if (isNaN(lr) || isNaN(threshold) || isNaN(maxEpoch) || maxEpoch < 1) {
    alert("Periksa kembali parameter konfigurasi!");
    return;
  }

  // Buat Perceptron baru
  perceptron = new Perceptron(2, lr, threshold);

  // Set bobot awal dari input user
  const w1 = parseFloat(els.initW1.value);
  const w2 = parseFloat(els.initW2.value);
  const b = parseFloat(els.initBias.value);
  if (!isNaN(w1) && !isNaN(w2) && !isNaN(b)) {
    perceptron.setWeights([w1, w2], b);
  }

  // Jalankan training
  const history = perceptron.train(dataset, maxEpoch);

  // Tampilkan status
  els.trainingStatus.style.display = "block";
  els.resultsContainer.style.display = "block";
  els.iterationSection.style.display = "block";

  const lastEpoch = history[history.length - 1];
  els.epochDisplay.textContent = lastEpoch.epoch;
  els.errorDisplay.textContent = lastEpoch.totalError;

  if (perceptron.isConverged()) {
    els.convergenceDisplay.textContent = "Konvergen ✓";
    els.convergenceDisplay.className = "status-value converged";
  } else {
    els.convergenceDisplay.textContent = "Tidak Konvergen ✗";
    els.convergenceDisplay.className = "status-value not-converged";
  }

  // Update semua visualisasi
  updateWeightDisplay();
  drawNetwork(perceptron.weights, perceptron.bias);
  renderErrorChart(history);
  renderIterationTable(history);

  // Scroll ke status
  els.trainingStatus.scrollIntoView({ behavior: "smooth", block: "center" });
}

/** Reset semua state */
function resetAll() {
  perceptron = null;
  els.trainingStatus.style.display = "none";
  els.resultsContainer.style.display = "none";
  els.iterationSection.style.display = "none";
  els.resultBox.style.display = "none";
  els.w1Display.textContent = "-";
  els.w2Display.textContent = "-";
  els.biasDisplay.textContent = "-";

  if (errorChart) {
    errorChart.destroy();
    errorChart = null;
  }

  drawNetwork();
}

// ================================================
// Error Chart (Chart.js)
// ================================================

function renderErrorChart(history) {
  const ctx = els.errorChartCanvas.getContext("2d");

  if (errorChart) {
    errorChart.destroy();
  }

  const labels = history.map((h) => h.epoch);
  const errors = history.map((h) => h.totalError);

  errorChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Total Misklasifikasi",
          data: errors,
          borderColor: "#6366f1",
          backgroundColor: "rgba(99, 102, 241, 0.08)",
          borderWidth: 2.5,
          fill: true,
          tension: 0.35,
          pointRadius: errors.length <= 25 ? 4 : 2,
          pointBackgroundColor: "#6366f1",
          pointBorderColor: "#8b5cf6",
          pointHoverRadius: 6,
          pointHoverBackgroundColor: "#a855f7",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { intersect: false, mode: "index" },
      plugins: {
        legend: {
          labels: {
            color: "#94a3b8",
            font: { family: "Inter", size: 12 },
          },
        },
        tooltip: {
          backgroundColor: "rgba(12, 12, 35, 0.95)",
          titleColor: "#e2e8f0",
          bodyColor: "#94a3b8",
          borderColor: "rgba(99, 102, 241, 0.3)",
          borderWidth: 1,
          padding: 10,
          titleFont: { family: "Inter", weight: "600" },
          bodyFont: { family: "JetBrains Mono", size: 12 },
        },
      },
      scales: {
        x: {
          title: {
            display: true,
            text: "Epoch",
            color: "#64748b",
            font: { family: "Inter", size: 12 },
          },
          ticks: { color: "#64748b", font: { size: 10 } },
          grid: { color: "rgba(255,255,255,0.04)" },
        },
        y: {
          beginAtZero: true,
          title: {
            display: true,
            text: "Total Misklasifikasi",
            color: "#64748b",
            font: { family: "Inter", size: 12 },
          },
          ticks: {
            color: "#64748b",
            font: { size: 10 },
            stepSize: 1,
          },
          grid: { color: "rgba(255,255,255,0.04)" },
        },
      },
    },
  });
}


// ================================================
// Iteration Table
// ================================================

function renderIterationTable(history) {
  els.iterationBody.innerHTML = "";

  history.forEach((epoch) => {
    epoch.samples.forEach((sample, sIdx) => {
      const tr = document.createElement("tr");

      if (!sample.match) {
        tr.style.background = "rgba(239, 68, 68, 0.04)";
      }

      tr.innerHTML = `
        <td>${sIdx === 0 ? epoch.epoch : ""}</td>
        <td>(${sample.inputs.join(", ")})</td>
        <td>${sample.target}</td>
        <td>${sample.output}</td>
        <td class="${!sample.match ? "error-cell" : "correct-cell"}">${!sample.match ? "Ya" : "-"}</td>
        <td>${sample.weightsAfter[0].toFixed(4)}</td>
        <td>${sample.weightsAfter[1].toFixed(4)}</td>
        <td>${sample.biasAfter.toFixed(4)}</td>
      `;
      els.iterationBody.appendChild(tr);
    });

    // Epoch summary row
    const summaryTr = document.createElement("tr");
    summaryTr.style.borderBottom = "2px solid rgba(99, 102, 241, 0.15)";
    summaryTr.innerHTML = `
      <td colspan="4" style="text-align:right; color: var(--text-muted); font-weight:600; font-family: Inter, sans-serif; font-size: 0.8rem;">
        Epoch ${epoch.epoch} — Total Misklasifikasi:
      </td>
      <td class="${epoch.totalError > 0 ? "error-cell" : "correct-cell"}" style="font-weight:700;">
        ${epoch.totalError}
      </td>
      <td colspan="3" style="color: var(--text-muted); font-size: 0.78rem;">
        W=[${epoch.weightsAfter.map((w) => w.toFixed(4)).join(", ")}]&nbsp; b=${epoch.biasAfter.toFixed(4)}
      </td>
    `;
    els.iterationBody.appendChild(summaryTr);
  });
}

// ================================================
// Testing / Prediction
// ================================================

function predictOutput() {
  if (!perceptron || !perceptron.trained) {
    alert("Model belum di-training! Silakan jalankan training terlebih dahulu.");
    return;
  }

  const x1 = parseFloat(els.testX1.value);
  const x2 = parseFloat(els.testX2.value);

  if (isNaN(x1) || isNaN(x2)) {
    alert("Masukkan nilai X1 dan X2 yang valid!");
    return;
  }

  const { net, output } = perceptron.predict([x1, x2]);
  const { weights, bias } = perceptron.getWeights();

  els.resultBox.style.display = "block";
  els.resultValue.textContent = output;
  els.resultDetail.innerHTML = `
    net = (${x1} × ${weights[0]}) + (${x2} × ${weights[1]}) + ${bias} = <strong>${net.toFixed(4)}</strong><br>
    f(${net.toFixed(4)}) = <strong>${output}</strong>
  `;

  // Highlight network output node
  drawNetwork(perceptron.weights, perceptron.bias, output);

  els.resultBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

// ================================================
// Event Listeners
// ================================================

els.loadOR.addEventListener("click", () => loadPreset(OR_GATE));
els.loadAND.addEventListener("click", () => loadPreset(AND_GATE));
els.loadNAND.addEventListener("click", () => loadPreset(NAND_GATE));
els.addData.addEventListener("click", addDataPoint);
els.clearData.addEventListener("click", () => {
  dataset = [];
  renderDatasetTable();
});
els.trainBtn.addEventListener("click", startTraining);
els.resetBtn.addEventListener("click", resetAll);
els.predictBtn.addEventListener("click", predictOutput);

// Enter key shortcuts
document.querySelectorAll("#dataset-section input").forEach((input) => {
  input.addEventListener("keypress", (e) => {
    if (e.key === "Enter") addDataPoint();
  });
});

document.querySelectorAll("#testing-section input").forEach((input) => {
  input.addEventListener("keypress", (e) => {
    if (e.key === "Enter") predictOutput();
  });
});

// Handle window resize — redraw canvases
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    drawNetwork(
      perceptron ? perceptron.weights : undefined,
      perceptron ? perceptron.bias : undefined
    );
  }, 150);
});

// ================================================
// Initialization
// ================================================

function init() {
  drawNetwork();
  loadPreset(OR_GATE); // Load OR gate by default
}

init();
