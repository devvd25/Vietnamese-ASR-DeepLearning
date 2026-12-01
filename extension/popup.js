import { formatSrtFromHistory, formatSrtTimestamp } from "./service-worker.js";

const form = document.getElementById("caption-form");
const modelSelect = document.getElementById("model");
const chunkSelect = document.getElementById("chunk-seconds");
const fontSizeSelect = document.getElementById("font-size");
const learningToggle = document.getElementById("learning-enabled");
const startButton = document.getElementById("start-button");
const stopButton = document.getElementById("stop-button");
const clearButton = document.getElementById("clear-button");
const statusMessage = document.getElementById("status-message");
const statusDot = document.getElementById("status-dot");
const historyContainer = document.getElementById("transcript-history");
const historyCount = document.getElementById("history-count");
const copyHistoryButton = document.getElementById("copy-history-button");
const exportSrtButton = document.getElementById("export-srt-button");

let currentHistory = [];

function send(type, payload = {}) {
  return chrome.runtime.sendMessage({ target: "service-worker", type, ...payload });
}

function renderHistory(history) {
  currentHistory = Array.isArray(history) ? history : [];
  if (historyCount) {
    historyCount.textContent = `${currentHistory.length} đoạn`;
  }
  if (!historyContainer) return;
  if (!currentHistory.length) {
    historyContainer.textContent = "Chưa có đoạn phụ đề nào trong phiên này.";
    return;
  }
  historyContainer.textContent = "";
  for (const item of currentHistory.slice(-30)) {
    const row = document.createElement("div");
    row.className = "history-item";
    const time = document.createElement("time");
    time.textContent = `[${formatSrtTimestamp(item.start_seconds).slice(3, 8)}]`;
    const span = document.createElement("span");
    span.textContent = item.text;
    row.append(time, span);
    historyContainer.append(row);
  }
  historyContainer.scrollTop = historyContainer.scrollHeight;
}

function render(state) {
  const busy = state.status === "connecting";
  statusMessage.textContent = state.message;
  statusDot.dataset.state = state.status === "idle" && state.serverReady ? "ready" : state.status;
  modelSelect.value = state.model || "wav2vec2_vietnamese";
  chunkSelect.value = String(state.chunkSeconds || 4);
  if (fontSizeSelect) fontSizeSelect.value = state.fontSize || "medium";
  learningToggle.checked = state.learningEnabled !== false;
  startButton.disabled = Boolean(state.active || busy || !state.serverReady || !state.tabSupported);
  stopButton.disabled = !state.active;
  modelSelect.disabled = Boolean(state.active || busy);
  chunkSelect.disabled = Boolean(state.active || busy);
  learningToggle.disabled = Boolean(state.active || busy);
  startButton.setAttribute("aria-busy", busy ? "true" : "false");
  renderHistory(state.history);
  if (!state.serverReady) {
    statusMessage.textContent = "Server local chưa chạy tại 127.0.0.1:8765.";
    statusDot.dataset.state = "error";
  } else if (!state.tabSupported && !state.active) {
    statusMessage.textContent = "Hãy mở một video trên youtube.com hoặc tab web có âm thanh.";
    statusDot.dataset.state = "connecting";
  }
}

async function update(type, payload = {}) {
  const response = await send(type, payload);
  if (response?.state) render(response.state);
  if (!response?.ok) throw new Error(response?.error || "Extension không phản hồi.");
  return response.state;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  startButton.disabled = true;
  startButton.setAttribute("aria-busy", "true");
  statusMessage.textContent = "Đang bắt đầu…";
  try {
    await update("start", {
      model: modelSelect.value,
      chunkSeconds: Number(chunkSelect.value),
      fontSize: fontSizeSelect ? fontSizeSelect.value : "medium",
      learningEnabled: learningToggle.checked,
    });
  } catch (error) {
    statusMessage.textContent = error.message;
    statusDot.dataset.state = "error";
  } finally {
    startButton.setAttribute("aria-busy", "false");
  }
});

stopButton.addEventListener("click", () => update("stop").catch((error) => {
  statusMessage.textContent = error.message;
  statusDot.dataset.state = "error";
}));

clearButton.addEventListener("click", () => update("clear").catch((error) => {
  statusMessage.textContent = error.message;
  statusDot.dataset.state = "error";
}));

copyHistoryButton?.addEventListener("click", async () => {
  const text = currentHistory.map((item) => item.text).join(" ").trim();
  if (!text) return;
  await navigator.clipboard.writeText(text).catch(() => {});
  statusMessage.textContent = "Đã sao chép toàn bộ văn bản phụ đề.";
});

exportSrtButton?.addEventListener("click", () => {
  const srt = formatSrtFromHistory(currentHistory);
  if (!srt) return;
  const blob = new Blob([srt], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "vietnamese-asr-captions.srt";
  link.click();
  URL.revokeObjectURL(url);
});

for (const control of [modelSelect, chunkSelect, fontSizeSelect, learningToggle].filter(Boolean)) {
  control.addEventListener("change", () => {
    send("save-preferences", {
      model: modelSelect.value,
      chunkSeconds: Number(chunkSelect.value),
      fontSize: fontSizeSelect ? fontSizeSelect.value : "medium",
      learningEnabled: learningToggle.checked,
    }).catch(() => {});
  });
}

chrome.runtime.onMessage.addListener((message) => {
  if (message.target === "popup" && message.type === "state") render(message.state);
});

update("get-state").catch((error) => {
  statusMessage.textContent = error.message;
  statusDot.dataset.state = "error";
});
