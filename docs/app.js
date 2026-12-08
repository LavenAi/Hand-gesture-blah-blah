import {
  DEFAULT_HF_BASE_URL,
  GESTURE_LABELS,
  HAND_CONNECTIONS,
  WebGestureRecognizer,
} from "./recognizer.js";

const GESTURE_META = {
  None: { label: "No Gesture", emoji: "✋" },
  Closed_Fist: { label: "Closed Fist", emoji: "✊" },
  Open_Palm: { label: "Open Palm", emoji: "🖐️" },
  Pointing_Up: { label: "Pointing Up", emoji: "☝️" },
  Thumb_Down: { label: "Thumb Down", emoji: "👎" },
  Thumb_Up: { label: "Thumb Up", emoji: "👍" },
  Victory: { label: "Victory", emoji: "✌️" },
  ILoveYou: { label: "I Love You", emoji: "🤟" },
};

const HAND_COLORS = ["#10b981", "#f59e0b", "#3b82f6", "#ec4899"];

const SAMPLES = [
  { id: "victory", title: "Victory", src: "samples/victory.jpg" },
  { id: "thumb_up", title: "Thumb Up", src: "samples/thumb_up.jpg" },
  { id: "fist", title: "Closed Fist", src: "samples/fist.jpg" },
  { id: "pointing_up", title: "Pointing Up", src: "samples/pointing_up.jpg" },
  { id: "right_hands", title: "Two Hands", src: "samples/right_hands.jpg" },
];

// DOM elements
const els = {
  statusBar: document.getElementById("model-status"),
  statusText: document.getElementById("model-status-text"),
  loadOverlay: document.getElementById("load-overlay"),
  loadLabel: document.getElementById("load-overlay-label"),
  loadDetail: document.getElementById("load-overlay-detail"),
  progressFill: document.getElementById("progress-fill"),
  errorBanner: document.getElementById("error-banner"),

  btnCamera: document.getElementById("btn-camera"),
  btnUpload: document.getElementById("btn-upload"),
  fileInput: document.getElementById("file-input"),
  chkSkeleton: document.getElementById("chk-skeleton"),
  chkRoi: document.getElementById("chk-roi"),
  chkMirror: document.getElementById("chk-mirror"),

  viewportShell: document.getElementById("viewport-shell"),
  viewportEmpty: document.getElementById("viewport-empty"),
  canvas: document.getElementById("output-canvas"),
  video: document.getElementById("webcam-video"),

  statLatency: document.getElementById("stat-latency"),
  statFps: document.getElementById("stat-fps"),
  statHands: document.getElementById("stat-hands"),
  statBackend: document.getElementById("stat-backend"),

  sampleStrip: document.getElementById("sample-strip"),

  handTabs: document.getElementById("hand-tabs"),
  gestureEmoji: document.getElementById("gesture-emoji"),
  gestureName: document.getElementById("gesture-name"),
  gestureMeta: document.getElementById("gesture-meta"),
  gestureScorePill: document.getElementById("gesture-score-pill"),
  scoreList: document.getElementById("score-list"),

  rangeMaxHands: document.getElementById("range-max-hands"),
  outMaxHands: document.getElementById("out-max-hands"),
  rangeDetConf: document.getElementById("range-det-conf"),
  outDetConf: document.getElementById("out-det-conf"),
  rangeGestureConf: document.getElementById("range-gesture-conf"),
  outGestureConf: document.getElementById("out-gesture-conf"),
  selectBackend: document.getElementById("select-backend"),
};

const ctx = els.canvas.getContext("2d");
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d", { willReadFrequently: true });

const recognizer = new WebGestureRecognizer();

const state = {
  ready: false,
  cameraActive: false,
  mediaStream: null,
  rafId: null,
  inferring: false,
  lastFrameImageData: null,
  lastHands: [],
  selectedHandIdx: 0,
  activeSampleId: null,
  fpsEma: 0,
  lastTickMs: 0,
};

function getOptions() {
  return {
    maxHands: Number(els.rangeMaxHands.value),
    minDetectionConfidence: Number(els.rangeDetConf.value),
    minPresenceConfidence: 0.5,
    minGestureConfidence: Number(els.rangeGestureConf.value),
  };
}

function showError(msg) {
  els.errorBanner.textContent = msg;
  els.errorBanner.hidden = false;
}

function clearError() {
  els.errorBanner.hidden = true;
  els.errorBanner.textContent = "";
}

function setStatus(kind, text) {
  els.statusBar.dataset.state = kind;
  els.statusText.textContent = text;
}

function buildScoreRows() {
  els.scoreList.innerHTML = "";
  for (const label of GESTURE_LABELS) {
    const row = document.createElement("div");
    row.className = "score-row";
    row.dataset.label = label;

    const name = document.createElement("span");
    name.className = "score-label";
    name.textContent = GESTURE_META[label]?.label || label;

    const track = document.createElement("div");
    track.className = "score-bar-track";
    const fill = document.createElement("div");
    fill.className = "score-bar-fill";
    track.appendChild(fill);

    const val = document.createElement("span");
    val.className = "score-value";
    val.textContent = "0%";

    row.append(name, track, val);
    els.scoreList.appendChild(row);
  }
}

function buildSampleButtons() {
  els.sampleStrip.innerHTML = "";
  for (const sample of SAMPLES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-btn";
    btn.id = `sample-${sample.id}`;
    btn.dataset.sampleId = sample.id;
    btn.disabled = true;

    const img = document.createElement("img");
    img.src = sample.src;
    img.alt = `${sample.title} sample hand gesture`;
    img.loading = "lazy";

    const caption = document.createElement("span");
    caption.textContent = sample.title;

    btn.append(img, caption);
    btn.addEventListener("click", () => loadSample(sample));
    els.sampleStrip.appendChild(btn);
  }
}

function setActiveSampleButton(sampleId) {
  state.activeSampleId = sampleId;
  for (const btn of els.sampleStrip.querySelectorAll(".sample-btn")) {
    btn.classList.toggle("active", btn.dataset.sampleId === sampleId);
  }
}

function renderCanvas(sourceImageData, hands) {
  if (!sourceImageData) return;
  const { width, height } = sourceImageData;
  if (els.canvas.width !== width || els.canvas.height !== height) {
    els.canvas.width = width;
    els.canvas.height = height;
  }
  ctx.putImageData(sourceImageData, 0, 0);

  const showSkeleton = els.chkSkeleton.checked;
  const showRoi = els.chkRoi.checked;
  const scaleFactor = Math.max(1, Math.min(width, height) / 420);

  hands.forEach((hand, idx) => {
    const color = HAND_COLORS[idx % HAND_COLORS.length];

    // Rotated ROI polygon
    if (showRoi) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2 * scaleFactor;
      ctx.setLineDash([6 * scaleFactor, 4 * scaleFactor]);
      ctx.beginPath();
      hand.roiCornersPx.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    // 21-keypoint hand skeleton
    if (showSkeleton) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4 * scaleFactor;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        const [ax, ay] = hand.landmarksPx[a];
        const [bx, by] = hand.landmarksPx[b];
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      }
      ctx.stroke();

      for (let i = 0; i < hand.landmarksPx.length; i++) {
        const [x, y] = hand.landmarksPx[i];
        const radius = (i === 0 ? 5.2 : 3.4) * scaleFactor;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? "#ef4444" : "#ffffff";
        ctx.fill();
        ctx.lineWidth = 1.6 * scaleFactor;
        ctx.strokeStyle = color;
        ctx.stroke();
      }
      ctx.restore();
    }

    // Floating gesture badge
    let minX = Infinity;
    let minY = Infinity;
    for (const [x, y] of hand.landmarksPx) {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
    }

    const displayName = GESTURE_META[hand.gesture]?.label || hand.gesture;
    const badgeText = `${hand.handedness} · ${displayName} (${Math.round(
      hand.gestureScore * 100
    )}%)`;
    const fontSize = Math.round(13 * scaleFactor);
    ctx.save();
    ctx.font = `600 ${fontSize}px "Instrument Sans", sans-serif`;
    const metrics = ctx.measureText(badgeText);
    const padX = 8 * scaleFactor;
    const padY = 5 * scaleFactor;
    const boxW = metrics.width + padX * 2;
    const boxH = fontSize + padY * 2;
    const bx = Math.max(8, Math.min(width - boxW - 8, minX));
    const by = Math.max(8, minY - boxH - 10 * scaleFactor);

    ctx.fillStyle = "rgba(21, 24, 28, 0.86)";
    ctx.beginPath();
    ctx.roundRect(bx, by, boxW, boxH, 6 * scaleFactor);
    ctx.fill();

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5 * scaleFactor;
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.textBaseline = "middle";
    ctx.fillText(badgeText, bx + padX, by + boxH * 0.5 + 0.5);
    ctx.restore();
  });
}

function updateInspector(hands) {
  els.statHands.textContent = String(hands.length);

  if (hands.length === 0) {
    els.handTabs.hidden = true;
    els.gestureEmoji.textContent = "—";
    els.gestureName.textContent = "No Hand Detected";
    els.gestureMeta.textContent = "Show a hand or choose a sample below";
    els.gestureScorePill.textContent = "0%";
    for (const row of els.scoreList.querySelectorAll(".score-row")) {
      row.classList.remove("is-top");
      row.querySelector(".score-bar-fill").style.width = "0%";
      row.querySelector(".score-value").textContent = "0%";
    }
    return;
  }

  if (state.selectedHandIdx >= hands.length) {
    state.selectedHandIdx = 0;
  }

  if (hands.length > 1) {
    els.handTabs.hidden = false;
    els.handTabs.innerHTML = "";
    hands.forEach((h, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `hand-tab${i === state.selectedHandIdx ? " active" : ""}`;
      btn.textContent = `Hand ${i + 1} (${h.handedness})`;
      btn.addEventListener("click", () => {
        state.selectedHandIdx = i;
        updateInspector(state.lastHands);
      });
      els.handTabs.appendChild(btn);
    });
  } else {
    els.handTabs.hidden = true;
  }

  const hand = hands[state.selectedHandIdx];
  const meta = GESTURE_META[hand.gesture] || { label: hand.gesture, emoji: "✋" };
  els.gestureEmoji.textContent = meta.emoji;
  els.gestureName.textContent = meta.label;
  els.gestureMeta.textContent = `${hand.handedness} hand · presence ${(
    hand.presence * 100
  ).toFixed(0)}% · wrist (${hand.landmarksNorm[0][0].toFixed(2)}, ${hand.landmarksNorm[0][1].toFixed(
    2
  )})`;
  els.gestureScorePill.textContent = `${Math.round(hand.gestureScore * 100)}%`;

  for (const row of els.scoreList.querySelectorAll(".score-row")) {
    const label = row.dataset.label;
    const score = hand.allGestureScores[label] ?? 0;
    const pct = Math.round(score * 100);
    row.classList.toggle("is-top", label === hand.gesture);
    row.querySelector(".score-bar-fill").style.width = `${(score * 100).toFixed(1)}%`;
    row.querySelector(".score-value").textContent = `${pct}%`;
  }
}

async function runOnStaticImageData(imageData) {
  if (!state.ready || !imageData) return;
  els.viewportEmpty.hidden = true;
  state.lastFrameImageData = imageData;

  const t0 = performance.now();
  const hands = await recognizer.recognizeImageData(imageData, getOptions());
  const elapsed = performance.now() - t0;

  state.lastHands = hands;
  els.statLatency.textContent = `${elapsed.toFixed(1)} ms`;
  els.statFps.textContent = "—";
  renderCanvas(imageData, hands);
  updateInspector(hands);
}

function imageElementToImageData(imgEl) {
  const maxDim = 960;
  let w = imgEl.naturalWidth || imgEl.width;
  let h = imgEl.naturalHeight || imgEl.height;
  if (Math.max(w, h) > maxDim) {
    const ratio = maxDim / Math.max(w, h);
    w = Math.round(w * ratio);
    h = Math.round(h * ratio);
  }
  captureCanvas.width = w;
  captureCanvas.height = h;
  captureCtx.setTransform(1, 0, 0, 1, 0, 0);
  captureCtx.drawImage(imgEl, 0, 0, w, h);
  return captureCtx.getImageData(0, 0, w, h);
}

async function loadSample(sample) {
  if (!state.ready) return;
  clearError();
  stopCamera();
  setActiveSampleButton(sample.id);

  const img = new Image();
  img.crossOrigin = "anonymous";
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = () => reject(new Error(`Could not load sample image: ${sample.src}`));
    img.src = sample.src;
  });
  const imageData = imageElementToImageData(img);
  await runOnStaticImageData(imageData);
}

async function loadUploadedFile(file) {
  if (!state.ready || !file) return;
  if (!file.type.startsWith("image/")) {
    showError("Please choose an image file (PNG, JPG, WebP, etc.).");
    return;
  }
  clearError();
  stopCamera();
  setActiveSampleButton(null);

  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("Could not decode the selected image."));
      img.src = url;
    });
    const imageData = imageElementToImageData(img);
    await runOnStaticImageData(imageData);
  } catch (err) {
    showError(err.message);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function stopCamera() {
  if (!state.cameraActive) return;
  state.cameraActive = false;
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.mediaStream) {
    for (const track of state.mediaStream.getTracks()) track.stop();
    state.mediaStream = null;
  }
  els.video.srcObject = null;
  els.btnCamera.classList.remove("btn-danger");
  els.btnCamera.classList.add("btn-primary");
  els.btnCamera.querySelector(".btn-camera-label").textContent = "Start Camera";
  els.statFps.textContent = "—";
}

async function startCamera() {
  if (!state.ready) return;
  clearError();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError(
      "Webcam access is unavailable in this browser context. Open this page over HTTPS (e.g., GitHub Pages) or localhost."
    );
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
    state.mediaStream = stream;
    els.video.srcObject = stream;
    await els.video.play();

    state.cameraActive = true;
    state.fpsEma = 0;
    state.lastTickMs = performance.now();
    setActiveSampleButton(null);
    els.viewportEmpty.hidden = true;
    els.btnCamera.classList.remove("btn-primary");
    els.btnCamera.classList.add("btn-danger");
    els.btnCamera.querySelector(".btn-camera-label").textContent = "Stop Camera";

    scheduleCameraFrame();
  } catch (err) {
    showError(
      err.name === "NotAllowedError"
        ? "Camera permission was denied. Allow camera access in your browser bar or test with a sample/uploaded image."
        : `Could not start camera: ${err.message}`
    );
  }
}

function scheduleCameraFrame() {
  if (!state.cameraActive) return;
  state.rafId = requestAnimationFrame(processCameraFrame);
}

async function processCameraFrame() {
  if (!state.cameraActive) return;
  if (state.inferring || els.video.readyState < 2) {
    scheduleCameraFrame();
    return;
  }

  state.inferring = true;
  try {
    const vw = els.video.videoWidth;
    const vh = els.video.videoHeight;
    if (vw > 0 && vh > 0) {
      if (captureCanvas.width !== vw || captureCanvas.height !== vh) {
        captureCanvas.width = vw;
        captureCanvas.height = vh;
      }

      if (els.chkMirror.checked) {
        captureCtx.setTransform(-1, 0, 0, 1, vw, 0);
      } else {
        captureCtx.setTransform(1, 0, 0, 1, 0, 0);
      }
      captureCtx.drawImage(els.video, 0, 0, vw, vh);
      captureCtx.setTransform(1, 0, 0, 1, 0, 0);

      const imageData = captureCtx.getImageData(0, 0, vw, vh);
      const t0 = performance.now();
      const hands = await recognizer.recognizeImageData(imageData, getOptions());
      const elapsed = performance.now() - t0;

      if (state.cameraActive) {
        const now = performance.now();
        const dt = now - state.lastTickMs;
        state.lastTickMs = now;
        if (dt > 0) {
          const instantFps = 1000 / dt;
          state.fpsEma = state.fpsEma === 0 ? instantFps : state.fpsEma * 0.8 + instantFps * 0.2;
        }
        state.lastFrameImageData = imageData;
        state.lastHands = hands;
        els.statLatency.textContent = `${elapsed.toFixed(1)} ms`;
        els.statFps.textContent = `${state.fpsEma.toFixed(1)} fps`;
        renderCanvas(imageData, hands);
        updateInspector(hands);
      }
    }
  } catch (err) {
    showError(`Inference error: ${err.message}`);
    stopCamera();
  } finally {
    state.inferring = false;
    if (state.cameraActive) {
      scheduleCameraFrame();
    }
  }
}

async function switchBackend(provider) {
  if (!state.ready) return;
  clearError();
  const wasCamera = state.cameraActive;
  if (wasCamera) stopCamera();

  state.ready = false;
  els.loadOverlay.hidden = false;
  els.loadLabel.textContent = `Switching to ${provider.toUpperCase()}…`;
  els.loadDetail.textContent = "Re-initializing 4 ONNX sessions";
  els.progressFill.style.width = "100%";
  setStatus("loading", `Initializing ${provider.toUpperCase()}…`);

  try {
    await recognizer.initSessions(provider);
    state.ready = true;
    els.statBackend.textContent = provider.toUpperCase();
    setStatus("ready", `4 models ready · ${provider.toUpperCase()}`);
    els.loadOverlay.hidden = true;
    if (wasCamera) {
      await startCamera();
    } else if (state.lastFrameImageData) {
      await runOnStaticImageData(state.lastFrameImageData);
    }
  } catch (err) {
    showError(
      `${provider.toUpperCase()} failed (${err.message}). Falling back to WASM.`
    );
    els.selectBackend.value = "wasm";
    await recognizer.initSessions("wasm");
    state.ready = true;
    els.statBackend.textContent = "WASM";
    setStatus("ready", "4 models ready · WASM");
    els.loadOverlay.hidden = true;
  }
}

function wireEvents() {
  els.btnCamera.addEventListener("click", () => {
    if (state.cameraActive) stopCamera();
    else startCamera();
  });

  els.btnUpload.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) loadUploadedFile(file);
    e.target.value = "";
  });

  // Drag & drop onto viewport
  els.viewportShell.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.viewportShell.classList.add("drag-over");
  });
  els.viewportShell.addEventListener("dragleave", () => {
    els.viewportShell.classList.remove("drag-over");
  });
  els.viewportShell.addEventListener("drop", (e) => {
    e.preventDefault();
    els.viewportShell.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) loadUploadedFile(file);
  });

  // Instant visual overlay toggles
  for (const chk of [els.chkSkeleton, els.chkRoi]) {
    chk.addEventListener("change", () => {
      if (!state.cameraActive && state.lastFrameImageData) {
        renderCanvas(state.lastFrameImageData, state.lastHands);
      }
    });
  }

  // Sensitivity controls
  const onParamChange = () => {
    els.outMaxHands.textContent = els.rangeMaxHands.value;
    els.outDetConf.textContent = Number(els.rangeDetConf.value).toFixed(2);
    els.outGestureConf.textContent = Number(els.rangeGestureConf.value).toFixed(2);
    if (!state.cameraActive && state.lastFrameImageData && state.ready) {
      runOnStaticImageData(state.lastFrameImageData);
    }
  };
  els.rangeMaxHands.addEventListener("input", onParamChange);
  els.rangeDetConf.addEventListener("input", onParamChange);
  els.rangeGestureConf.addEventListener("input", onParamChange);

  els.selectBackend.addEventListener("change", (e) => {
    switchBackend(e.target.value);
  });
}

async function bootstrap() {
  buildScoreRows();
  buildSampleButtons();
  wireEvents();

  if (!("gpu" in navigator)) {
    const webgpuOpt = els.selectBackend.querySelector('option[value="webgpu"]');
    if (webgpuOpt) {
      webgpuOpt.disabled = true;
      webgpuOpt.textContent = "WebGPU (not supported in this browser)";
    }
  }

  const params = new URLSearchParams(window.location.search);
  const useLocalModels = params.get("local") === "1";
  const baseUrl = useLocalModels
    ? "../models/mediapipe-gesture-recognizer/onnx"
    : DEFAULT_HF_BASE_URL;

  setStatus("loading", "Loading 4 ONNX models…");
  els.loadOverlay.hidden = false;

  try {
    await recognizer.load({
      baseUrl,
      provider: "wasm",
      onProgress: ({ loaded, total, stage }) => {
        if (stage === "initializing") {
          els.loadLabel.textContent = "Compiling ONNX sessions…";
          els.loadDetail.textContent = "Starting WebAssembly runtime";
          els.progressFill.style.width = "100%";
        } else {
          const pct = total > 0 ? Math.min(100, (loaded / total) * 100) : 0;
          const mbLoaded = (loaded / (1024 * 1024)).toFixed(1);
          const mbTotal = (total / (1024 * 1024)).toFixed(1);
          els.loadLabel.textContent = "Downloading MediaPipe ONNX models…";
          els.loadDetail.textContent = `${mbLoaded} / ${mbTotal} MB (cached after first load)`;
          els.progressFill.style.width = `${pct.toFixed(1)}%`;
        }
      },
    });

    state.ready = true;
    els.loadOverlay.hidden = true;
    els.btnCamera.disabled = false;
    els.btnUpload.disabled = false;
    els.selectBackend.disabled = false;
    for (const btn of els.sampleStrip.querySelectorAll(".sample-btn")) {
      btn.disabled = false;
    }

    els.statBackend.textContent = "WASM";
    setStatus("ready", "4 models ready · WASM");

    // Immediately demonstrate on the first sample image
    await loadSample(SAMPLES[0]);
  } catch (err) {
    els.loadOverlay.hidden = true;
    setStatus("error", "Model load failed");
    showError(
      `Failed to initialize ONNX models: ${err.message}. Check your internet connection and reload.`
    );
  }
}

bootstrap();
