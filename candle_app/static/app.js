const pairEl = document.getElementById("pair");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const historyBody = document.getElementById("historyBody");
const statsLine = document.getElementById("statsLine");
let currentId = null;

function setBusy(busy, text) {
  document.querySelectorAll("button").forEach((btn) => { btn.disabled = busy; });
  statusEl.textContent = text;
}

function renderStats(stats) {
  if (!stats || !stats.graded) {
    statsLine.textContent = "No graded predictions yet.";
    return;
  }
  statsLine.textContent = `${stats.correct} correct out of ${stats.graded} graded calls (${stats.accuracy}%).`;
}

function renderHistory(rows) {
  historyBody.innerHTML = "";
  (rows || []).forEach((row) => {
    const tr = document.createElement("tr");
    const result = row.status === "graded"
      ? `${row.actual} / ${row.correct ? "right" : "wrong"}`
      : "pending";
    tr.innerHTML = `<td>${row.symbol}</td><td>${row.timeframe}</td><td>${row.prediction}</td><td>${row.up_pct}%</td><td>${row.down_pct}%</td><td>${result}</td>`;
    historyBody.appendChild(tr);
  });
}

async function loadHistory() {
  const res = await fetch("/api/history");
  const data = await res.json();
  renderHistory(data.recent);
  renderStats(data.stats);
}

async function predict(timeframe) {
  setBusy(true, `Training or loading ${pairEl.value} ${timeframe} model...`);
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol: pairEl.value, timeframe }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed");
    currentId = data.id;
    resultEl.classList.remove("hidden");
    document.getElementById("resultPair").textContent = data.symbol;
    document.getElementById("resultTf").textContent = data.timeframe;
    document.getElementById("resultBar").textContent = `Last closed bar ${data.bar_time}  close ${data.close}`;
    document.getElementById("upPct").textContent = `${data.up_pct}%`;
    document.getElementById("downPct").textContent = `${data.down_pct}%`;
    document.getElementById("callLine").textContent = `Call: ${data.prediction}. After the next candle closes, mark the result so the app can learn.`;
    setBusy(false, "Prediction ready.");
    await loadHistory();
  } catch (err) {
    setBusy(false, err.message);
  }
}

async function feedback(action) {
  if (!currentId) return;
  setBusy(true, "Saving result and retraining...");
  try {
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: currentId, action }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Feedback failed");
    if (data.ready === false) {
      setBusy(false, data.message);
      return;
    }
    renderHistory(data.recent);
    renderStats(data.stats);
    setBusy(false, "Result saved. The model retrained on this feedback.");
  } catch (err) {
    setBusy(false, err.message);
  }
}

document.getElementById("predM5").addEventListener("click", () => predict("M5"));
document.getElementById("predM15").addEventListener("click", () => predict("M15"));
document.getElementById("btnRight").addEventListener("click", () => feedback("right"));
document.getElementById("btnWrong").addEventListener("click", () => feedback("wrong"));
document.getElementById("btnCheck").addEventListener("click", () => feedback("check"));
loadHistory();
