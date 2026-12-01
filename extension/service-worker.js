const SERVER_HTTP = "http://127.0.0.1:8765";
const SERVER_WS = "ws://127.0.0.1:8765/ws/captions";
const OFFSCREEN_URL = "offscreen.html";
const MAX_HISTORY_ITEMS = 200;

const DEFAULT_STATE = {
  active: false,
  status: "idle",
  message: "Sẵn sàng tạo phụ đề.",
  model: "wav2vec2_vietnamese",
  chunkSeconds: 4,
  fontSize: "medium",
  learningEnabled: true,
  learningSamples: 0,
  tabId: null,
  serverReady: false,
  tabSupported: false,
  history: [],
};

export function formatSrtTimestamp(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const totalMs = Math.round(safe * 1000);
  const hours = Math.floor(totalMs / 3_600_000);
  const minutes = Math.floor((totalMs % 3_600_000) / 60_000);
  const secs = Math.floor((totalMs % 60_000) / 1000);
  const ms = totalMs % 1000;
  return (
    String(hours).padStart(2, "0") +
    ":" +
    String(minutes).padStart(2, "0") +
    ":" +
    String(secs).padStart(2, "0") +
    "," +
    String(ms).padStart(3, "0")
  );
}

export function formatSrtFromHistory(history) {
  if (!Array.isArray(history) || !history.length) return "";
  return history
    .filter((item) => item && String(item.text || "").trim())
    .map((item, idx) => {
      const start = formatSrtTimestamp(item.start_seconds ?? idx * 4);
      const end = formatSrtTimestamp(item.end_seconds ?? (idx + 1) * 4);
      return `${idx + 1}\n${start} --> ${end}\n${String(item.text).trim()}`;
    })
    .join("\n\n");
}

async function readState() {
  const stored = await chrome.storage.session.get("captionState");
  return { ...DEFAULT_STATE, ...(stored.captionState || {}) };
}

async function writeState(patch) {
  const state = { ...(await readState()), ...patch };
  await chrome.storage.session.set({ captionState: state });
  chrome.runtime.sendMessage({ target: "popup", type: "state", state }).catch(() => {});
  return state;
}

export function isSupportedWebTab(tab) {
  try {
    if (!tab?.id || !tab?.url) return false;
    const parsed = new URL(tab.url);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

async function activeTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function serverIsReady() {
  try {
    const response = await fetch(`${SERVER_HTTP}/health`, { cache: "no-store" });
    return response.ok;
  } catch {
    return false;
  }
}

async function ensureOffscreenDocument() {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_URL);
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [offscreenUrl],
  });
  if (contexts.length > 0) return;
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ["USER_MEDIA"],
    justification: "Thu âm thanh tab trình duyệt để tạo phụ đề tiếng Việt local.",
  });
}

async function ensureContentOverlayInjected(tab) {
  if (!tab?.id) return;
  try {
    const hostname = new URL(tab.url || "").hostname;
    const isYouTube = ["www.youtube.com", "m.youtube.com", "music.youtube.com"].includes(hostname);
    if (!isYouTube && chrome.scripting?.executeScript) {
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        files: ["content.js"],
      });
    }
  } catch {
    // Best-effort injection for non-YouTube pages.
  }
}

async function sendToTab(tabId, message) {
  if (!tabId) return;
  try {
    await chrome.tabs.sendMessage(tabId, { target: "content", ...message });
  } catch {
    // The content script may be unavailable while the tab is navigating.
  }
}

async function stateForPopup() {
  const [state, tab, ready] = await Promise.all([
    readState(),
    activeTab(),
    serverIsReady(),
  ]);
  return writeState({
    ...state,
    serverReady: ready,
    tabSupported: isSupportedWebTab(tab),
  });
}

async function startCaptions(message) {
  const tab = await activeTab();
  if (!isSupportedWebTab(tab)) {
    throw new Error("Hãy mở một tab video/âm thanh (YouTube hoặc trang web http/https) trước khi bắt đầu.");
  }
  if (!(await serverIsReady())) {
    throw new Error("Server local chưa chạy tại 127.0.0.1:8765.");
  }
  await ensureContentOverlayInjected(tab);
  await ensureOffscreenDocument();
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
  const model = message.model === "whisper_fine_tuned"
    ? "whisper_fine_tuned"
    : "wav2vec2_vietnamese";
  const chunkSeconds = [2, 3, 4, 5, 6].includes(Number(message.chunkSeconds))
    ? Number(message.chunkSeconds)
    : 4;
  const fontSize = ["small", "medium", "large"].includes(message.fontSize)
    ? message.fontSize
    : "medium";
  const learningEnabled = message.learningEnabled !== false;
  await writeState({
    active: true,
    status: "connecting",
    message: "Đang kết nối âm thanh tab…",
    model,
    chunkSeconds,
    fontSize,
    learningEnabled,
    tabId: tab.id,
    serverReady: true,
    tabSupported: true,
  });
  await sendToTab(tab.id, { type: "session-starting", fontSize });
  await chrome.runtime.sendMessage({
    target: "offscreen",
    type: "start",
    streamId,
    tabId: tab.id,
    model,
    chunkSeconds,
    learningEnabled,
    serverUrl: SERVER_WS,
  });
  return readState();
}

async function stopCaptions() {
  const state = await readState();
  await chrome.runtime.sendMessage({ target: "offscreen", type: "stop" }).catch(() => {});
  await sendToTab(state.tabId, { type: "session-stopped" });
  return writeState({
    active: false,
    status: "idle",
    message: "Đã dừng phụ đề.",
  });
}

async function clearCaptions() {
  const state = await readState();
  await sendToTab(state.tabId, { type: "clear" });
  return writeState({ history: [] });
}

async function relayOffscreenMessage(message) {
  const state = await readState();
  if (message.eventType === "caption") {
    await sendToTab(state.tabId, message.event);
    const text = String(message.event?.text || "").trim();
    const history = Array.isArray(state.history) ? [...state.history] : [];
    if (text) {
      history.push({
        sequence: message.event.sequence,
        start_seconds: message.event.start_seconds ?? 0,
        end_seconds: message.event.end_seconds ?? 0,
        text,
      });
    }
    return writeState({
      status: "listening",
      message: `Đang tạo phụ đề · đoạn ${message.event.sequence}`,
      history: history.slice(-MAX_HISTORY_ITEMS),
    });
  }
  if (message.eventType === "silence") {
    await sendToTab(state.tabId, message.event);
    return state;
  }
  if (message.eventType === "learning") {
    const total = Number(message.event?.total_samples || 0);
    return writeState({
      learningSamples: total,
      message: message.event?.accepted
        ? `Đang học có kiểm soát · đã lưu ${total} mẫu`
        : `Đang nghe · ${total} mẫu học đủ tin cậy`,
    });
  }
  if (message.eventType === "status") {
    await sendToTab(state.tabId, {
      type: "status",
      status: message.status,
      message: message.message,
    });
    return writeState({
      active: message.status !== "idle" && message.status !== "error",
      status: message.status,
      message: message.message,
    });
  }
  if (message.eventType === "error") {
    await sendToTab(state.tabId, {
      type: "error",
      message: message.message,
    });
    return writeState({ active: false, status: "error", message: message.message });
  }
  return state;
}

async function routeMessage(message) {
  switch (message.type) {
    case "get-state":
      return stateForPopup();
    case "start":
      return startCaptions(message);
    case "stop":
      return stopCaptions();
    case "clear":
      return clearCaptions();
    case "save-preferences": {
      const current = await readState();
      const fontSize = ["small", "medium", "large"].includes(message.fontSize)
        ? message.fontSize
        : current.fontSize || "medium";
      if (current.tabId && message.fontSize) {
        await sendToTab(current.tabId, { type: "set-style", fontSize });
      }
      return writeState({
        model: message.model,
        chunkSeconds: Number(message.chunkSeconds),
        fontSize,
        learningEnabled: message.learningEnabled !== false,
      });
    }
    case "offscreen-event":
      return relayOffscreenMessage(message);
    default:
      throw new Error("Yêu cầu extension không hợp lệ.");
  }
}

if (typeof chrome !== "undefined" && chrome.runtime) {
  chrome.runtime.onInstalled?.addListener(() => {
    chrome.storage.session.set({ captionState: DEFAULT_STATE });
  });

  chrome.tabs?.onRemoved?.addListener(async (closedTabId) => {
    const state = await readState();
    if (state.active && state.tabId === closedTabId) {
      await stopCaptions();
    }
  });

  chrome.commands?.onCommand?.addListener(async (command) => {
    if (command !== "toggle-captions") return;
    const state = await readState();
    if (state.active) {
      await stopCaptions();
    } else {
      await startCaptions(state).catch(() => {});
    }
  });

  chrome.runtime.onMessage?.addListener((message, _sender, sendResponse) => {
    if (message.target !== "service-worker") return false;
    routeMessage(message)
      .then((state) => sendResponse({ ok: true, state }))
      .catch(async (error) => {
        const state = await writeState({
          active: false,
          status: "error",
          message: error?.message || "Extension gặp lỗi không xác định.",
        });
        sendResponse({ ok: false, error: state.message, state });
      });
    return true;
  });
}
