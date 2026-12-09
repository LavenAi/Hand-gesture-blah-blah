import { soundCues } from "./audio.js";
import { LslDatasetCollector } from "./collector.js";
import { LearnSession, ReflexGame, RpsGame, detectRpsMove } from "./games.js";
import {
  DEFAULT_HF_BASE_URL,
  GESTURE_LABELS,
  HAND_CONNECTIONS,
  WebGestureRecognizer,
} from "./recognizer.js";
import { SIGN_CATALOG } from "./signs.js";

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

const els = {
  // Header
  modeTabs: document.querySelectorAll(".mode-tab"),
  btnMute: document.getElementById("btn-mute"),
  iconSoundOn: document.getElementById("icon-sound-on"),
  iconSoundOff: document.getElementById("icon-sound-off"),
  statusBar: document.getElementById("model-status"),
  statusText: document.getElementById("model-status-text"),

  // Stage & Toolbar
  btnCamera: document.getElementById("btn-camera"),
  btnUpload: document.getElementById("btn-upload"),
  fileInput: document.getElementById("file-input"),
  chkSkeleton: document.getElementById("chk-skeleton"),
  chkRoi: document.getElementById("chk-roi"),
  chkMirror: document.getElementById("chk-mirror"),
  errorBanner: document.getElementById("error-banner"),

  viewportShell: document.getElementById("viewport-shell"),
  viewportEmpty: document.getElementById("viewport-empty"),
  canvas: document.getElementById("output-canvas"),
  video: document.getElementById("webcam-video"),
  stageHud: document.getElementById("stage-hud"),
  stageHudLeft: document.getElementById("stage-hud-left"),
  stageHudRight: document.getElementById("stage-hud-right"),
  stageCenterBanner: document.getElementById("stage-center-banner"),
  stageCountdownBadge: document.getElementById("stage-countdown-badge"),
  stageHoldTrack: document.getElementById("stage-hold-track"),
  stageHoldFill: document.getElementById("stage-hold-fill"),

  loadOverlay: document.getElementById("load-overlay"),
  loadLabel: document.getElementById("load-overlay-label"),
  loadDetail: document.getElementById("load-overlay-detail"),
  progressFill: document.getElementById("progress-fill"),

  statLatency: document.getElementById("stat-latency"),
  statFps: document.getElementById("stat-fps"),
  statHands: document.getElementById("stat-hands"),
  statBackend: document.getElementById("stat-backend"),
  sampleStrip: document.getElementById("sample-strip"),

  // Mode Panes
  paneCollect: document.getElementById("pane-collect"),
  paneLearn: document.getElementById("pane-learn"),
  paneArcade: document.getElementById("pane-arcade"),
  paneSandbox: document.getElementById("pane-sandbox"),

  // Collect LSL Mode
  collectTotalBadge: document.getElementById("collect-total-badge"),
  inputSignerId: document.getElementById("input-signer-id"),
  selectLslClass: document.getElementById("select-lsl-class"),
  btnCaptureOne: document.getElementById("btn-capture-one"),
  btnCaptureBurst: document.getElementById("btn-capture-burst"),
  btnCollectUndo: document.getElementById("btn-collect-undo"),
  btnCollectClearClass: document.getElementById("btn-collect-clear-class"),
  chkCollectPreview: document.getElementById("chk-collect-preview"),
  collectPreviewBox: document.getElementById("collect-preview-box"),
  collectPreviewPred: document.getElementById("collect-preview-pred"),
  collectPreviewScore: document.getElementById("collect-preview-score"),
  inputNewLao: document.getElementById("input-new-lao"),
  inputNewRoman: document.getElementById("input-new-roman"),
  btnAddClass: document.getElementById("btn-add-class"),
  classCountList: document.getElementById("class-count-list"),
  btnExportDataset: document.getElementById("btn-export-dataset"),
  btnImportDataset: document.getElementById("btn-import-dataset"),
  btnCollectClearAll: document.getElementById("btn-collect-clear-all"),
  datasetFileInput: document.getElementById("dataset-file-input"),

  // Learn Mode
  btnLearnReset: document.getElementById("btn-learn-reset"),
  learnMasteredCount: document.getElementById("learn-mastered-count"),
  learnStreak: document.getElementById("learn-streak"),
  learnProgressFill: document.getElementById("learn-progress-fill"),
  learnEmoji: document.getElementById("learn-emoji"),
  learnCategory: document.getElementById("learn-category"),
  learnTitle: document.getElementById("learn-title"),
  learnInstruction: document.getElementById("learn-instruction"),
  fingerGrid: document.getElementById("finger-grid"),
  coachFeedback: document.getElementById("coach-feedback"),
  learnHoldFill: document.getElementById("learn-hold-fill"),
  btnLearnPrev: document.getElementById("btn-learn-prev"),
  btnLearnSample: document.getElementById("btn-learn-sample"),
  btnLearnNext: document.getElementById("btn-learn-next"),
  signPickerGrid: document.getElementById("sign-picker-grid"),

  // Arcade Mode
  subBtns: document.querySelectorAll(".submode-btn"),
  arcadeReflex: document.getElementById("arcade-reflex"),
  arcadeRps: document.getElementById("arcade-rps"),

  // Reflex
  reflexScore: document.getElementById("reflex-score"),
  reflexTime: document.getElementById("reflex-time"),
  reflexBest: document.getElementById("reflex-best"),
  reflexEmoji: document.getElementById("reflex-emoji"),
  reflexStreak: document.getElementById("reflex-streak"),
  reflexTargetTitle: document.getElementById("reflex-target-title"),
  reflexTargetHint: document.getElementById("reflex-target-hint"),
  reflexHoldFill: document.getElementById("reflex-hold-fill"),
  reflexSummary: document.getElementById("reflex-summary"),
  btnReflexStart: document.getElementById("btn-reflex-start"),
  btnReflexSkip: document.getElementById("btn-reflex-skip"),

  // RPS
  rpsWins: document.getElementById("rps-wins"),
  rpsDraws: document.getElementById("rps-draws"),
  rpsLosses: document.getElementById("rps-losses"),
  rpsPlayerEmoji: document.getElementById("rps-player-emoji"),
  rpsPlayerName: document.getElementById("rps-player-name"),
  rpsAiEmoji: document.getElementById("rps-ai-emoji"),
  rpsAiName: document.getElementById("rps-ai-name"),
  rpsOutcome: document.getElementById("rps-outcome"),
  btnRpsPlay: document.getElementById("btn-rps-play"),
  btnRpsShoot: document.getElementById("btn-rps-shoot"),
  btnRpsReset: document.getElementById("btn-rps-reset"),

  // Sandbox Mode
  sandboxPanelTitle: document.getElementById("sandbox-panel-title"),
  handTabs: document.getElementById("hand-tabs"),
  gestureEmoji: document.getElementById("gesture-emoji"),
  gestureName: document.getElementById("gesture-name"),
  gestureMeta: document.getElementById("gesture-meta"),
  gestureScorePill: document.getElementById("gesture-score-pill"),
  scoreList: document.getElementById("score-list"),
  selectClassifierHead: document.getElementById("select-classifier-head"),
  customModelBadge: document.getElementById("custom-model-badge"),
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
const collector = new LslDatasetCollector();
const learn = new LearnSession({ holdMs: 650 });
const reflex = new ReflexGame({ durationMs: 45000, holdMs: 320 });
const rps = new RpsGame();

const state = {
  ready: false,
  mode: "learn", // collect | learn | arcade | sandbox
  arcadeSub: "reflex", // reflex | rps
  classifierHead: "mediapipe", // mediapipe | custom
  cameraActive: false,
  mediaStream: null,
  rafId: null,
  timerIntervalId: null,
  autoAdvanceTimer: null,
  inferring: false,
  lastFrameImageData: null,
  lastHands: [],
  selectedHandIdx: 0,
  activeSampleId: null,
  fpsEma: 0,
  lastFrameTimeMs: 0,
  lastTimerTickMs: 0,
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

/* ============================================================================
 * UI Builders
 * ========================================================================== */

function getActiveSandboxLabels() {
  if (state.classifierHead === "custom" && recognizer.customMeta) {
    const displayMap = recognizer.customMeta.display_names || {};
    return recognizer.customMeta.labels.map((lbl) => ({
      key: lbl,
      label: displayMap[lbl] || lbl,
    }));
  }
  return GESTURE_LABELS.map((lbl) => ({
    key: lbl,
    label: GESTURE_META[lbl]?.label || lbl,
  }));
}

function buildScoreRows() {
  els.scoreList.innerHTML = "";
  for (const item of getActiveSandboxLabels()) {
    const row = document.createElement("div");
    row.className = "score-row";
    row.dataset.label = item.key;

    const name = document.createElement("span");
    name.className = "score-label";
    name.textContent = item.label;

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

function buildSignPicker() {
  els.signPickerGrid.innerHTML = "";
  SIGN_CATALOG.forEach((sign, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sign-pick-btn";
    btn.id = `pick-sign-${sign.id}`;
    btn.dataset.index = String(idx);

    const label = document.createElement("span");
    label.textContent = `${sign.emoji} ${sign.shortName}`;

    const check = document.createElement("span");
    check.className = "sign-pick-check";
    check.textContent = learn.mastered.has(sign.id) ? "✓" : "";

    btn.append(label, check);
    btn.addEventListener("click", () => {
      clearTimeout(state.autoAdvanceTimer);
      learn.selectSign(idx);
      renderLearnTarget();
      evaluateActiveMode(state.lastHands, 0, performance.now(), { isStatic: !state.cameraActive });
    });
    els.signPickerGrid.appendChild(btn);
  });
}

function renderCollectorUi() {
  els.inputSignerId.value = collector.signerId;
  els.collectTotalBadge.textContent = `${collector.samples.length} sample${
    collector.samples.length === 1 ? "" : "s"
  }`;

  // Sync select options
  els.selectLslClass.innerHTML = "";
  for (const cls of collector.classes) {
    const opt = document.createElement("option");
    opt.value = cls.id;
    opt.textContent = cls.display;
    if (cls.id === collector.activeClassId) opt.selected = true;
    els.selectLslClass.appendChild(opt);
  }

  // Burst button state
  if (collector.burstRemaining > 0) {
    const done = collector.burstTotal - collector.burstRemaining;
    els.btnCaptureBurst.textContent = `Recording ${done}/${collector.burstTotal}…`;
    els.btnCaptureBurst.classList.add("btn-danger");
  } else {
    els.btnCaptureBurst.textContent = "Record Burst (30)";
    els.btnCaptureBurst.classList.remove("btn-danger");
  }

  // Per-class balance list (target 30 samples per class)
  const counts = collector.getClassCounts();
  els.classCountList.innerHTML = "";
  for (const cls of collector.classes) {
    const count = counts.get(cls.id) || 0;
    const row = document.createElement("div");
    row.className = `class-count-row${cls.id === collector.activeClassId ? " active" : ""}`;
    row.dataset.classId = cls.id;

    const name = document.createElement("span");
    name.className = "class-count-name";
    name.textContent = cls.display;

    const bar = document.createElement("div");
    bar.className = "class-count-bar";
    const fill = document.createElement("div");
    fill.className = "class-count-bar-fill";
    fill.style.width = `${Math.min(100, (count / 30) * 100)}%`;
    bar.appendChild(fill);

    const num = document.createElement("span");
    num.className = "class-count-num";
    num.textContent = `${count}/30`;

    row.append(name, bar, num);
    row.addEventListener("click", () => {
      collector.setActiveClass(cls.id);
      renderCollectorUi();
    });
    els.classCountList.appendChild(row);
  }

  els.btnExportDataset.disabled = collector.samples.length === 0;
  els.btnCollectUndo.disabled = collector.samples.length === 0;
  els.collectPreviewBox.hidden = !collector.livePreview;
}

function setActiveSampleButton(sampleId) {
  state.activeSampleId = sampleId;
  for (const btn of els.sampleStrip.querySelectorAll(".sample-btn")) {
    btn.classList.toggle("active", btn.dataset.sampleId === sampleId);
  }
}

/* ============================================================================
 * Canvas Rendering
 * ========================================================================== */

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

    // Choose badge label depending on active mode / classifier head
    const useCustom = state.mode === "sandbox" && state.classifierHead === "custom" && hand.customGesture;
    const badgeLabel = useCustom
      ? hand.customGestureDisplay
      : GESTURE_META[hand.gesture]?.label || hand.gesture;
    const badgeScore = useCustom ? hand.customGestureScore : hand.gestureScore;

    if (state.mode === "sandbox" || useCustom || hand.gesture !== "None") {
      let minX = Infinity;
      let minY = Infinity;
      for (const [x, y] of hand.landmarksPx) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
      }

      const badgeText = `${hand.handedness} · ${badgeLabel} (${Math.round(badgeScore * 100)}%)`;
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

      ctx.fillStyle = "rgba(21, 24, 28, 0.84)";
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
    }
  });
}

/* ============================================================================
 * Mode Renderers
 * ========================================================================== */

function renderLearnTarget() {
  const sign = learn.currentSign;
  els.learnEmoji.textContent = sign.emoji;
  els.learnCategory.textContent = sign.category;
  els.learnTitle.textContent = sign.title;
  els.learnInstruction.textContent = sign.instruction;

  els.learnMasteredCount.textContent = `${learn.mastered.size} / ${SIGN_CATALOG.length}`;
  els.learnStreak.textContent = String(learn.streak);
  els.learnProgressFill.style.width = `${(learn.mastered.size / SIGN_CATALOG.length) * 100}%`;

  if (sign.sampleId) {
    els.btnLearnSample.hidden = false;
    els.btnLearnSample.dataset.sampleId = sign.sampleId;
  } else {
    els.btnLearnSample.hidden = true;
  }

  for (const btn of els.signPickerGrid.querySelectorAll(".sign-pick-btn")) {
    const idx = Number(btn.dataset.index);
    const s = SIGN_CATALOG[idx];
    btn.classList.toggle("active", idx === learn.signIndex);
    btn.querySelector(".sign-pick-check").textContent = learn.mastered.has(s.id) ? "✓" : "";
  }
}

function renderLearnEvaluation(res) {
  els.fingerGrid.innerHTML = "";
  for (const ch of res.evaluation.checks) {
    const chip = document.createElement("div");
    chip.className = "finger-chip";
    chip.dataset.state = ch.state;

    const icon = document.createElement("span");
    icon.className = "finger-chip-icon";
    icon.textContent =
      ch.state === "pass" ? "✓" : ch.state === "fail" ? "✗" : ch.state === "optional" ? "•" : "—";

    const label = document.createElement("span");
    label.textContent = ch.label;

    chip.append(icon, label);
    els.fingerGrid.appendChild(chip);
  }

  const pct = Math.round(res.holdProgress * 100);
  els.learnHoldFill.style.width = `${pct}%`;

  if (res.justMastered) {
    soundCues.success();
    renderLearnTarget();
    els.coachFeedback.dataset.state = "match";
    els.coachFeedback.textContent = `✓ Mastered ${res.sign.shortName}!`;
    if (state.cameraActive) {
      clearTimeout(state.autoAdvanceTimer);
      state.autoAdvanceTimer = setTimeout(() => {
        if (state.mode === "learn" && state.cameraActive) {
          learn.next();
          renderLearnTarget();
        }
      }, 950);
    }
  } else if (res.evaluation.matched) {
    els.coachFeedback.dataset.state = "match";
    els.coachFeedback.textContent =
      res.holdProgress >= 1 ? `✓ Matched ${res.sign.shortName}` : "Great form — hold steady…";
  } else {
    els.coachFeedback.dataset.state = "idle";
    els.coachFeedback.textContent = res.evaluation.hint;
  }

  els.stageHoldTrack.hidden = false;
  els.stageHoldFill.style.width = `${pct}%`;
  els.stageHud.hidden = !state.cameraActive;
  if (state.cameraActive) {
    els.stageHudLeft.textContent = `${res.sign.emoji} Practice: ${res.sign.title}`;
    els.stageHudRight.textContent = `${res.masteredCount}/${res.totalSigns} mastered`;
  }
  els.stageCenterBanner.hidden = true;
}

function renderReflexUi(res = null) {
  els.reflexScore.textContent = String(reflex.score);
  els.reflexTime.textContent = `${(reflex.remainingMs / 1000).toFixed(1)}s`;
  els.reflexBest.textContent = String(reflex.bestScore);

  const pct = res ? Math.round((res.holdProgress || 0) * 100) : 0;
  els.reflexHoldFill.style.width = `${pct}%`;

  if (reflex.phase === "playing") {
    els.reflexEmoji.textContent = reflex.target.emoji;
    els.reflexStreak.textContent = `Streak ${reflex.streak} · x${reflex.multiplier} Multiplier`;
    els.reflexTargetTitle.textContent = reflex.target.shortName;
    els.reflexTargetHint.textContent = reflex.target.instruction;
    els.reflexSummary.hidden = true;
    els.btnReflexStart.textContent = "Stop Blitz";
    els.btnReflexStart.classList.remove("btn-primary");
    els.btnReflexStart.classList.add("btn-danger");
    els.btnReflexSkip.disabled = false;

    els.stageHud.hidden = false;
    els.stageHudLeft.textContent = `Show: ${reflex.target.emoji} ${reflex.target.shortName}`;
    els.stageHudRight.textContent = `${(reflex.remainingMs / 1000).toFixed(1)}s · ${reflex.score} pts (x${reflex.multiplier})`;
    els.stageHoldTrack.hidden = false;
    els.stageHoldFill.style.width = `${pct}%`;
    els.stageCenterBanner.hidden = true;
  } else {
    els.btnReflexStart.textContent = reflex.phase === "finished" ? "Play Again (45s)" : "Start 45s Blitz";
    els.btnReflexStart.classList.remove("btn-danger");
    els.btnReflexStart.classList.add("btn-primary");
    els.btnReflexSkip.disabled = true;
    els.stageHud.hidden = true;
    els.stageHoldTrack.hidden = true;
    els.stageCenterBanner.hidden = true;

    if (reflex.phase === "finished") {
      els.reflexEmoji.textContent = "🏆";
      els.reflexStreak.textContent = `Round Complete · Best ${reflex.bestScore}`;
      els.reflexTargetTitle.textContent = `${reflex.score} Points`;
      els.reflexTargetHint.textContent = "Hit Play Again to beat your score.";
      const avg = reflex.avgReactionMs ? ` · Avg ${reflex.avgReactionMs} ms` : "";
      els.reflexSummary.textContent = `Matched ${reflex.hits} signs · Best streak ${reflex.bestStreak}${avg}`;
      els.reflexSummary.hidden = false;
    } else {
      els.reflexEmoji.textContent = "⚡";
      els.reflexStreak.textContent = `45s Blitz · Best ${reflex.bestScore}`;
      els.reflexTargetTitle.textContent = "Ready to Play";
      els.reflexTargetHint.textContent =
        "Start your camera (or click samples) and hit Start 45s Blitz to match gestures fast.";
      els.reflexSummary.hidden = true;
    }
  }
}

function renderRpsUi(liveMove = null) {
  els.rpsWins.textContent = String(rps.stats.wins);
  els.rpsDraws.textContent = String(rps.stats.draws);
  els.rpsLosses.textContent = String(rps.stats.losses);

  if (rps.phase === "countdown") {
    const sec = Math.max(1, Math.ceil(rps.countdownMs / 1000));
    els.rpsPlayerEmoji.textContent = liveMove ? liveMove.emoji : "✋";
    els.rpsPlayerName.textContent = liveMove ? `${liveMove.label} (ready)` : "Hold a move…";
    els.rpsAiEmoji.textContent = "🤖";
    els.rpsAiName.textContent = "Choosing…";
    els.rpsOutcome.dataset.outcome = "idle";
    els.rpsOutcome.textContent = `Get ready… ${sec}`;
    els.btnRpsPlay.disabled = true;

    els.stageHud.hidden = false;
    els.stageHudLeft.textContent = liveMove
      ? `Detected: ${liveMove.emoji} ${liveMove.label}`
      : "Show Rock ✊, Paper 🖐️, or Scissors ✌️";
    els.stageHudRight.textContent = "Rock · Paper · Scissors";
    els.stageCenterBanner.hidden = false;
    els.stageCountdownBadge.textContent = String(sec);
    els.stageHoldTrack.hidden = true;
  } else if (rps.phase === "result") {
    els.rpsPlayerEmoji.textContent = rps.playerMove ? rps.playerMove.emoji : "❓";
    els.rpsPlayerName.textContent = rps.playerMove ? rps.playerMove.label : "No valid move";
    els.rpsAiEmoji.textContent = rps.aiMove ? rps.aiMove.emoji : "🤖";
    els.rpsAiName.textContent = rps.aiMove ? rps.aiMove.label : "Waiting";
    els.rpsOutcome.dataset.outcome = rps.outcome === "none" ? "idle" : rps.outcome;

    if (rps.outcome === "win") {
      els.rpsOutcome.textContent = `You Win! ${rps.playerMove.label} beats ${rps.aiMove.label}`;
    } else if (rps.outcome === "lose") {
      els.rpsOutcome.textContent = `AI Wins! ${rps.aiMove.label} beats ${rps.playerMove.label}`;
    } else if (rps.outcome === "draw") {
      els.rpsOutcome.textContent = `Draw! Both chose ${rps.aiMove.label}`;
    } else {
      els.rpsOutcome.textContent = "No Rock, Paper, or Scissors hand detected — try again!";
    }
    els.btnRpsPlay.disabled = !state.ready;
    els.stageHud.hidden = true;
    els.stageCenterBanner.hidden = true;
    els.stageHoldTrack.hidden = true;
  } else {
    els.rpsPlayerEmoji.textContent = liveMove ? liveMove.emoji : "❓";
    els.rpsPlayerName.textContent = liveMove ? `${liveMove.label} detected` : "Show a move";
    els.rpsAiEmoji.textContent = "🤖";
    els.rpsAiName.textContent = "Waiting";
    els.rpsOutcome.dataset.outcome = "idle";
    els.rpsOutcome.textContent = "Hold Rock, Paper, or Scissors and start a round";
    els.btnRpsPlay.disabled = !state.ready;
    els.stageHud.hidden = true;
    els.stageCenterBanner.hidden = true;
    els.stageHoldTrack.hidden = true;
  }
}

function updateSandboxInspector(hands) {
  const useCustom = state.classifierHead === "custom" && Boolean(recognizer.customMeta);
  els.sandboxPanelTitle.textContent = useCustom
    ? "Detected Lao Sign (Custom ONNX)"
    : "Detected Gesture (MediaPipe)";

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
        updateSandboxInspector(state.lastHands);
      });
      els.handTabs.appendChild(btn);
    });
  } else {
    els.handTabs.hidden = true;
  }

  const hand = hands[state.selectedHandIdx];
  if (useCustom && hand.customAllScores) {
    els.gestureEmoji.textContent = "🇱🇦";
    els.gestureName.textContent = hand.customGestureDisplay || "No Match";
    els.gestureScorePill.textContent = `${Math.round(hand.customGestureScore * 100)}%`;
  } else {
    const meta = GESTURE_META[hand.gesture] || { label: hand.gesture, emoji: "✋" };
    els.gestureEmoji.textContent = meta.emoji;
    els.gestureName.textContent = meta.label;
    els.gestureScorePill.textContent = `${Math.round(hand.gestureScore * 100)}%`;
  }

  els.gestureMeta.textContent = `${hand.handedness} hand · presence ${(
    hand.presence * 100
  ).toFixed(0)}% · wrist (${hand.landmarksNorm[0][0].toFixed(2)}, ${hand.landmarksNorm[0][1].toFixed(
    2
  )})`;

  const scoresSource = useCustom && hand.customAllScores ? hand.customAllScores : hand.allGestureScores;
  const topKey = useCustom ? hand.customGesture : hand.gesture;

  for (const row of els.scoreList.querySelectorAll(".score-row")) {
    const key = row.dataset.label;
    const score = scoresSource[key] ?? 0;
    const pct = Math.round(score * 100);
    row.classList.toggle("is-top", key === topKey);
    row.querySelector(".score-bar-fill").style.width = `${(score * 100).toFixed(1)}%`;
    row.querySelector(".score-value").textContent = `${pct}%`;
  }
}

function updateCollectorFrame(hands) {
  const hand = hands[0] || null;

  // Handle burst recording on webcam frames
  if (collector.burstRemaining > 0 && hand) {
    collector.recordHand(hand);
    collector.burstRemaining -= 1;
    if (collector.burstRemaining === 0) {
      soundCues.success();
    }
    renderCollectorUi();
  }

  // Handle live in-browser cosine k-NN preview
  if (collector.livePreview) {
    const pred = collector.predictLiveKnn(hand);
    if (pred) {
      els.collectPreviewPred.textContent = pred.displayName;
      els.collectPreviewScore.textContent = `${Math.round(pred.confidence * 100)}%`;
    } else {
      els.collectPreviewPred.textContent = hand
        ? "Record ≥ 2 signs to test"
        : "Show a hand to test";
      els.collectPreviewScore.textContent = "—";
    }
  }

  // Stage HUD for Collect mode
  if (collector.burstRemaining > 0) {
    const done = collector.burstTotal - collector.burstRemaining;
    const cls = collector.getActiveClass();
    els.stageHud.hidden = false;
    els.stageHudLeft.textContent = `Recording ${cls.display}`;
    els.stageHudRight.textContent = `${done} / ${collector.burstTotal}`;
    els.stageHoldTrack.hidden = false;
    els.stageHoldFill.style.width = `${(done / collector.burstTotal) * 100}%`;
  } else if (collector.livePreview && hand) {
    const pred = collector.predictLiveKnn(hand);
    els.stageHud.hidden = !pred;
    if (pred) {
      els.stageHudLeft.textContent = `Live LSL Preview: ${pred.displayName}`;
      els.stageHudRight.textContent = `${Math.round(pred.confidence * 100)}% k-NN`;
    }
    els.stageHoldTrack.hidden = true;
  } else {
    els.stageHud.hidden = true;
    els.stageHoldTrack.hidden = true;
  }
  els.stageCenterBanner.hidden = true;
}

function evaluateActiveMode(hands, dtMs, nowMs, { isStatic = false } = {}) {
  els.statHands.textContent = String(hands.length);
  updateSandboxInspector(hands);

  if (state.mode === "collect") {
    updateCollectorFrame(hands);
  } else if (state.mode === "learn") {
    const res = learn.update(hands, dtMs, { isStatic });
    renderLearnEvaluation(res);
  } else if (state.mode === "arcade") {
    if (state.arcadeSub === "reflex") {
      const res = reflex.update(hands, dtMs, nowMs, { isStatic });
      if (res.scored) soundCues.success();
      if (res.finished) soundCues.win();
      renderReflexUi(res);
    } else {
      const res = rps.update(hands, dtMs);
      if (res.ticked) soundCues.tick();
      if (res.resolved) {
        if (res.outcome === "win") soundCues.win();
        else if (res.outcome === "lose") soundCues.lose();
        else soundCues.draw();
      }
      renderRpsUi(res.liveMove);
    }
  } else {
    els.stageHud.hidden = true;
    els.stageCenterBanner.hidden = true;
    els.stageHoldTrack.hidden = true;
  }
}

/* ============================================================================
 * Mode Switching & Timer Heartbeat
 * ========================================================================== */

function ensureTimerLoop() {
  if (state.timerIntervalId !== null) return;
  state.lastTimerTickMs = performance.now();
  state.timerIntervalId = setInterval(() => {
    const now = performance.now();
    const dt = now - state.lastTimerTickMs;
    state.lastTimerTickMs = now;

    if (state.mode === "arcade" && state.arcadeSub === "reflex" && reflex.phase === "playing") {
      if (!state.cameraActive) {
        const res = reflex.update(state.lastHands, dt, now, { isStatic: false });
        if (res.scored) soundCues.success();
        if (res.finished) soundCues.win();
        renderReflexUi(res);
      }
    } else if (state.mode === "arcade" && state.arcadeSub === "rps" && rps.phase === "countdown") {
      if (!state.cameraActive) {
        const res = rps.update(state.lastHands, dt);
        if (res.ticked) soundCues.tick();
        if (res.resolved) {
          if (res.outcome === "win") soundCues.win();
          else if (res.outcome === "lose") soundCues.lose();
          else soundCues.draw();
        }
        renderRpsUi(res.liveMove);
      }
    }
  }, 80);
}

function setMode(mode) {
  state.mode = mode;
  clearTimeout(state.autoAdvanceTimer);
  if (mode !== "arcade" && reflex.phase === "playing") {
    reflex.stop();
  }
  if (mode !== "collect" && collector.burstRemaining > 0) {
    collector.stopBurst();
  }

  for (const tab of els.modeTabs) {
    tab.classList.toggle("active", tab.dataset.mode === mode);
  }
  els.paneCollect.hidden = mode !== "collect";
  els.paneLearn.hidden = mode !== "learn";
  els.paneArcade.hidden = mode !== "arcade";
  els.paneSandbox.hidden = mode !== "sandbox";

  if (mode === "collect") {
    renderCollectorUi();
  } else if (mode === "learn") {
    renderLearnTarget();
  } else if (mode === "arcade") {
    renderReflexUi();
    renderRpsUi(detectRpsMove(state.lastHands));
  }

  if (state.lastFrameImageData) {
    renderCanvas(state.lastFrameImageData, state.lastHands);
    evaluateActiveMode(state.lastHands, 0, performance.now(), { isStatic: !state.cameraActive });
  }
}

function setArcadeSub(sub) {
  state.arcadeSub = sub;
  if (sub !== "reflex" && reflex.phase === "playing") {
    reflex.stop();
  }
  for (const btn of els.subBtns) {
    btn.classList.toggle("active", btn.dataset.sub === sub);
  }
  els.arcadeReflex.hidden = sub !== "reflex";
  els.arcadeRps.hidden = sub !== "rps";
  if (sub === "reflex") {
    renderReflexUi();
  } else {
    renderRpsUi(detectRpsMove(state.lastHands));
  }
}

/* ============================================================================
 * Image / Sample / Camera Pipeline
 * ========================================================================== */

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
  evaluateActiveMode(hands, 0, performance.now(), { isStatic: true });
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
  clearTimeout(state.autoAdvanceTimer);
  collector.stopBurst();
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
      "Webcam access is unavailable in this browser context. Open this page over HTTPS (GitHub Pages) or localhost."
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
    state.lastFrameTimeMs = performance.now();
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
        const dt = Math.min(250, Math.max(0, now - state.lastFrameTimeMs));
        state.lastFrameTimeMs = now;
        if (dt > 0) {
          const instantFps = 1000 / dt;
          state.fpsEma = state.fpsEma === 0 ? instantFps : state.fpsEma * 0.8 + instantFps * 0.2;
        }
        state.lastFrameImageData = imageData;
        state.lastHands = hands;
        els.statLatency.textContent = `${elapsed.toFixed(1)} ms`;
        els.statFps.textContent = `${state.fpsEma.toFixed(1)} fps`;
        renderCanvas(imageData, hands);
        evaluateActiveMode(hands, dt, now, { isStatic: false });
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
    setStatus("ready", `Models ready · ${provider.toUpperCase()}`);
    els.loadOverlay.hidden = true;
    if (wasCamera) {
      await startCamera();
    } else if (state.lastFrameImageData) {
      await runOnStaticImageData(state.lastFrameImageData);
    }
  } catch (err) {
    showError(`${provider.toUpperCase()} failed (${err.message}). Falling back to WASM.`);
    els.selectBackend.value = "wasm";
    await recognizer.initSessions("wasm");
    state.ready = true;
    els.statBackend.textContent = "WASM";
    setStatus("ready", "Models ready · WASM");
    els.loadOverlay.hidden = true;
  }
}

/* ============================================================================
 * Event Wiring
 * ========================================================================== */

function wireEvents() {
  for (const tab of els.modeTabs) {
    tab.addEventListener("click", () => setMode(tab.dataset.mode));
  }

  for (const btn of els.subBtns) {
    btn.addEventListener("click", () => setArcadeSub(btn.dataset.sub));
  }

  els.btnMute.addEventListener("click", () => {
    soundCues.muted = !soundCues.muted;
    els.btnMute.setAttribute("aria-pressed", String(soundCues.muted));
    els.iconSoundOn.hidden = soundCues.muted;
    els.iconSoundOff.hidden = !soundCues.muted;
  });

  // Camera & Upload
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

  for (const chk of [els.chkSkeleton, els.chkRoi]) {
    chk.addEventListener("change", () => {
      if (!state.cameraActive && state.lastFrameImageData) {
        renderCanvas(state.lastFrameImageData, state.lastHands);
      }
    });
  }

  // Collect LSL Mode controls
  els.inputSignerId.addEventListener("change", (e) => {
    collector.setSignerId(e.target.value);
  });

  els.selectLslClass.addEventListener("change", (e) => {
    collector.setActiveClass(e.target.value);
    renderCollectorUi();
  });

  els.btnAddClass.addEventListener("click", () => {
    const addedId = collector.addCustomClass(els.inputNewLao.value, els.inputNewRoman.value);
    if (addedId) {
      els.inputNewLao.value = "";
      els.inputNewRoman.value = "";
      renderCollectorUi();
    }
  });

  els.btnCaptureOne.addEventListener("click", () => {
    clearError();
    const hand = state.lastHands[0];
    if (!hand) {
      showError("No hand detected in the viewport — show a hand first before capturing.");
      return;
    }
    collector.recordHand(hand);
    soundCues.tick();
    renderCollectorUi();
    updateCollectorFrame(state.lastHands);
  });

  els.btnCaptureBurst.addEventListener("click", () => {
    clearError();
    if (collector.burstRemaining > 0) {
      collector.stopBurst();
      renderCollectorUi();
      return;
    }
    if (!state.cameraActive) {
      showError("Start Camera first to record a 30-frame live burst (or use Capture 1 Frame on images).");
      return;
    }
    collector.startBurst(30);
    soundCues.tick();
    renderCollectorUi();
  });

  els.btnCollectUndo.addEventListener("click", () => {
    collector.undoLast();
    renderCollectorUi();
    updateCollectorFrame(state.lastHands);
  });

  els.btnCollectClearClass.addEventListener("click", () => {
    collector.clearClass(collector.activeClassId);
    renderCollectorUi();
    updateCollectorFrame(state.lastHands);
  });

  els.btnCollectClearAll.addEventListener("click", () => {
    collector.clearAll();
    renderCollectorUi();
    updateCollectorFrame(state.lastHands);
  });

  els.chkCollectPreview.addEventListener("change", (e) => {
    collector.livePreview = e.target.checked;
    renderCollectorUi();
    updateCollectorFrame(state.lastHands);
  });

  els.btnExportDataset.addEventListener("click", () => {
    const payload = collector.exportPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `lsl_dataset_${collector.signerId}_${payload.total_samples}samples.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  els.btnImportDataset.addEventListener("click", () => els.datasetFileInput.click());
  els.datasetFileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const payload = JSON.parse(await file.text());
      const added = collector.importPayload(payload);
      clearError();
      renderCollectorUi();
      if (added === 0) showError("No valid LSL samples found in that JSON file.");
    } catch (err) {
      showError(`Failed to import JSON: ${err.message}`);
    } finally {
      e.target.value = "";
    }
  });

  // Learn Mode controls
  els.btnLearnPrev.addEventListener("click", () => {
    clearTimeout(state.autoAdvanceTimer);
    learn.prev();
    renderLearnTarget();
    evaluateActiveMode(state.lastHands, 0, performance.now(), { isStatic: !state.cameraActive });
  });

  els.btnLearnNext.addEventListener("click", () => {
    clearTimeout(state.autoAdvanceTimer);
    learn.next();
    renderLearnTarget();
    evaluateActiveMode(state.lastHands, 0, performance.now(), { isStatic: !state.cameraActive });
  });

  els.btnLearnSample.addEventListener("click", () => {
    const sample = SAMPLES.find((s) => s.id === els.btnLearnSample.dataset.sampleId);
    if (sample) loadSample(sample);
  });

  els.btnLearnReset.addEventListener("click", () => {
    clearTimeout(state.autoAdvanceTimer);
    learn.resetProgress();
    renderLearnTarget();
    evaluateActiveMode(state.lastHands, 0, performance.now(), { isStatic: !state.cameraActive });
  });

  // Reflex Blitz controls
  els.btnReflexStart.addEventListener("click", () => {
    if (reflex.phase === "playing") {
      reflex.stop();
      renderReflexUi();
    } else {
      reflex.start(performance.now());
      soundCues.tick();
      renderReflexUi();
    }
  });

  els.btnReflexSkip.addEventListener("click", () => {
    reflex.skip(performance.now());
    soundCues.tick();
    renderReflexUi();
  });

  // Rock-Paper-Scissors controls
  els.btnRpsPlay.addEventListener("click", () => {
    rps.startRound();
    soundCues.tick();
    renderRpsUi(detectRpsMove(state.lastHands));
  });

  els.btnRpsShoot.addEventListener("click", () => {
    const outcome = rps.resolve(state.lastHands);
    if (outcome === "win") soundCues.win();
    else if (outcome === "lose") soundCues.lose();
    else soundCues.draw();
    renderRpsUi(detectRpsMove(state.lastHands));
  });

  els.btnRpsReset.addEventListener("click", () => {
    rps.resetStats();
    renderRpsUi(detectRpsMove(state.lastHands));
  });

  // Sandbox Classifier Head & Settings
  els.selectClassifierHead.addEventListener("change", (e) => {
    state.classifierHead = e.target.value;
    buildScoreRows();
    if (state.lastFrameImageData) {
      renderCanvas(state.lastFrameImageData, state.lastHands);
      updateSandboxInspector(state.lastHands);
    }
  });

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

/* ============================================================================
 * Bootstrap
 * ========================================================================== */

async function bootstrap() {
  buildScoreRows();
  buildSampleButtons();
  buildSignPicker();
  renderCollectorUi();
  renderLearnTarget();
  renderReflexUi();
  renderRpsUi();
  wireEvents();
  ensureTimerLoop();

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

  setStatus("loading", "Loading ONNX models…");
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

    // Auto-detect deployed custom trained LSL ONNX classifier in docs/models/
    const customMeta = await recognizer.tryLoadCustomClassifierFromUrl("models");
    if (customMeta) {
      const customOpt = els.selectClassifierHead.querySelector('option[value="custom"]');
      if (customOpt) {
        customOpt.disabled = false;
        customOpt.textContent = `Custom LSL ONNX (${customMeta.labels.length} classes)`;
      }
      const acc = customMeta.metrics?.test_accuracy
        ? ` · Test Acc ${(customMeta.metrics.test_accuracy * 100).toFixed(1)}%`
        : "";
      els.customModelBadge.dataset.active = "true";
      els.customModelBadge.textContent = `Loaded: ${customMeta.labels.length} LSL classes${acc}`;
    }

    state.ready = true;
    els.loadOverlay.hidden = true;
    els.btnCamera.disabled = false;
    els.btnUpload.disabled = false;
    els.btnCaptureOne.disabled = false;
    els.btnCaptureBurst.disabled = false;
    els.selectBackend.disabled = false;
    els.btnReflexStart.disabled = false;
    els.btnRpsPlay.disabled = false;
    els.btnRpsShoot.disabled = false;
    for (const btn of els.sampleStrip.querySelectorAll(".sample-btn")) {
      btn.disabled = false;
    }

    els.statBackend.textContent = "WASM";
    setStatus(
      "ready",
      customMeta ? "4 + 1 custom LSL ONNX ready" : "4 models ready · WASM"
    );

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
