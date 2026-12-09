/**
 * 4-stage MediaPipe Gesture Recognizer running client-side via ONNX Runtime Web.
 *
 * Mirrors `anira::models::handtracking` geometry and tensor conventions for
 * `anira-project/mediapipe-gesture-recognizer`:
 *   1. hand_detector.onnx            [1, 192, 192, 3] -> boxes [1, 2016, 18], scores [1, 2016, 1]
 *   2. hand_landmarks_detector.onnx  [1, 224, 224, 3] -> landmarks [1, 63], presence [1, 1], handedness [1, 1], world [1, 63]
 *   3. gesture_embedder.onnx         hand [1, 21, 3], handedness [1, 1], world_hand [1, 21, 3] -> embedding [1, 128]
 *   4. canned_gesture_classifier.onnx embedding [1, 128] -> scores [1, 8]
 */

export const DETECTOR_INPUT_SIZE = 192;
export const LANDMARK_INPUT_SIZE = 224;
export const NUM_ANCHORS = 2016;
export const NUM_LANDMARKS = 21;
export const NMS_IOU_THRESHOLD = 0.3;

export const GESTURE_LABELS = [
  "None",
  "Closed_Fist",
  "Open_Palm",
  "Pointing_Up",
  "Thumb_Down",
  "Thumb_Up",
  "Victory",
  "ILoveYou",
];

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export const DEFAULT_HF_BASE_URL =
  "https://huggingface.co/anira-project/mediapipe-gesture-recognizer/resolve/main/onnx";

const MODEL_FILES = [
  { key: "detector", file: "hand_detector.onnx", approxBytes: 4589448 },
  { key: "landmarks", file: "hand_landmarks_detector.onnx", approxBytes: 10903281 },
  { key: "embedder", file: "gesture_embedder.onnx", approxBytes: 546144 },
  { key: "classifier", file: "canned_gesture_classifier.onnx", approxBytes: 6469 },
];

class Affine2D {
  constructor(m00 = 1, m01 = 0, m02 = 0, m10 = 0, m11 = 1, m12 = 0) {
    this.m00 = m00;
    this.m01 = m01;
    this.m02 = m02;
    this.m10 = m10;
    this.m11 = m11;
    this.m12 = m12;
  }

  static translation(dx, dy) {
    return new Affine2D(1, 0, dx, 0, 1, dy);
  }

  followedBy(n) {
    return new Affine2D(
      n.m00 * this.m00 + n.m01 * this.m10,
      n.m00 * this.m01 + n.m01 * this.m11,
      n.m00 * this.m02 + n.m01 * this.m12 + n.m02,
      n.m10 * this.m00 + n.m11 * this.m10,
      n.m10 * this.m01 + n.m11 * this.m11,
      n.m10 * this.m02 + n.m11 * this.m12 + n.m12
    );
  }

  translated(dx, dy) {
    return this.followedBy(Affine2D.translation(dx, dy));
  }

  rotated(radians) {
    const c = Math.cos(radians);
    const s = Math.sin(radians);
    return this.followedBy(new Affine2D(c, -s, 0, s, c, 0));
  }

  scaled(factor) {
    return this.followedBy(new Affine2D(factor, 0, 0, 0, factor, 0));
  }

  inverted() {
    const det = this.m00 * this.m11 - this.m01 * this.m10;
    const inv = det !== 0 ? 1 / det : 0;
    const i00 = this.m11 * inv;
    const i01 = -this.m01 * inv;
    const i10 = -this.m10 * inv;
    const i11 = this.m00 * inv;
    return new Affine2D(
      i00,
      i01,
      -(i00 * this.m02 + i01 * this.m12),
      i10,
      i11,
      -(i10 * this.m02 + i11 * this.m12)
    );
  }

  transformPoint(x, y) {
    return [
      this.m00 * x + this.m01 * y + this.m02,
      this.m10 * x + this.m11 * y + this.m12,
    ];
  }
}

function generateSsdAnchors() {
  const strides = [8, 16, 16, 16];
  const anchors = new Float32Array(NUM_ANCHORS * 2);
  let out = 0;
  let layer = 0;
  while (layer < strides.length) {
    let lastSame = layer;
    let anchorsPerCell = 0;
    while (lastSame < strides.length && strides[lastSame] === strides[layer]) {
      lastSame++;
      anchorsPerCell += 2;
    }
    const mapSize = DETECTOR_INPUT_SIZE / strides[layer];
    for (let y = 0; y < mapSize; y++) {
      const cy = (y + 0.5) / mapSize;
      for (let x = 0; x < mapSize; x++) {
        const cx = (x + 0.5) / mapSize;
        for (let a = 0; a < anchorsPerCell; a++) {
          anchors[out++] = cx;
          anchors[out++] = cy;
        }
      }
    }
    layer = lastSame;
  }
  return anchors;
}

function intersectionOverUnion(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const iw = Math.max(0, x2 - x1);
  const ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function rotationFromPoints(fromX, fromY, toX, toY) {
  return Math.PI * 0.5 - Math.atan2(-(toY - fromY), toX - fromX);
}

function shiftAlongRotatedY(cx, cy, rotation, shift, size) {
  return [
    cx - Math.sin(rotation) * shift * size,
    cy + Math.cos(rotation) * shift * size,
  ];
}

function letterboxGeometry(width, height) {
  const side = Math.max(width, height);
  return { side, padX: (side - width) * 0.5, padY: (side - height) * 0.5 };
}

function letterboxDestToSource(lb) {
  return Affine2D.translation(lb.padX, lb.padY)
    .scaled(DETECTOR_INPUT_SIZE / lb.side)
    .inverted();
}

function roiFrameToCrop(roi) {
  return Affine2D.translation(-roi.cx, -roi.cy)
    .rotated(-roi.rotation)
    .scaled(LANDMARK_INPUT_SIZE / roi.size)
    .translated(LANDMARK_INPUT_SIZE * 0.5, LANDMARK_INPUT_SIZE * 0.5);
}

function sampleRgbaToTensorRgb(rgba, width, height, destToSource, destSize, out) {
  const m00 = destToSource.m00;
  const m01 = destToSource.m01;
  const m02 = destToSource.m02;
  const m10 = destToSource.m10;
  const m11 = destToSource.m11;
  const m12 = destToSource.m12;
  const inv255 = 1 / 255;

  let ptr = 0;
  for (let y = 0; y < destSize; y++) {
    const dy = y + 0.5;
    const rowBaseX = m01 * dy + m02 - 0.5;
    const rowBaseY = m11 * dy + m12 - 0.5;

    for (let x = 0; x < destSize; x++) {
      const dx = x + 0.5;
      const sx = m00 * dx + rowBaseX;
      const sy = m10 * dx + rowBaseY;

      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = x0 + 1;
      const y1 = y0 + 1;
      const tx = sx - x0;
      const ty = sy - y0;

      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;

      let r = 0;
      let g = 0;
      let b = 0;

      if (y0 >= 0 && y0 < height) {
        const rowOffset = y0 * width;
        if (x0 >= 0 && x0 < width) {
          const i = (rowOffset + x0) * 4;
          r += rgba[i] * w00;
          g += rgba[i + 1] * w00;
          b += rgba[i + 2] * w00;
        }
        if (x1 >= 0 && x1 < width) {
          const i = (rowOffset + x1) * 4;
          r += rgba[i] * w10;
          g += rgba[i + 1] * w10;
          b += rgba[i + 2] * w10;
        }
      }
      if (y1 >= 0 && y1 < height) {
        const rowOffset = y1 * width;
        if (x0 >= 0 && x0 < width) {
          const i = (rowOffset + x0) * 4;
          r += rgba[i] * w01;
          g += rgba[i + 1] * w01;
          b += rgba[i + 2] * w01;
        }
        if (x1 >= 0 && x1 < width) {
          const i = (rowOffset + x1) * 4;
          r += rgba[i] * w11;
          g += rgba[i + 1] * w11;
          b += rgba[i + 2] * w11;
        }
      }

      out[ptr++] = r * inv255;
      out[ptr++] = g * inv255;
      out[ptr++] = b * inv255;
    }
  }
}

function decodePalmRois(boxes, scores, anchors, minConfidence, maxHands, lb) {
  const candidates = [];
  for (let i = 0; i < NUM_ANCHORS; i++) {
    const raw = Math.max(-100, Math.min(100, scores[i]));
    const prob = 1 / (1 + Math.exp(-raw));
    if (prob >= minConfidence) {
      candidates.push({ prob, index: i });
    }
  }
  candidates.sort((a, b) => b.prob - a.prob);

  const invScale = 1 / DETECTOR_INPUT_SIZE;
  const keptBoxes = [];
  const rois = [];

  for (let c = 0; c < candidates.length && rois.length < maxHands; c++) {
    const idx = candidates[c].index;
    const base = idx * 18;
    const ax = anchors[idx * 2];
    const ay = anchors[idx * 2 + 1];

    const cx = boxes[base] * invScale + ax;
    const cy = boxes[base + 1] * invScale + ay;
    const bw = boxes[base + 2] * invScale;
    const bh = boxes[base + 3] * invScale;
    const box = { x: cx - bw * 0.5, y: cy - bh * 0.5, w: bw, h: bh };

    let suppressed = false;
    for (let k = 0; k < keptBoxes.length; k++) {
      if (intersectionOverUnion(box, keptBoxes[k]) > NMS_IOU_THRESHOLD) {
        suppressed = true;
        break;
      }
    }
    if (suppressed) continue;

    const frameCx = (box.x + box.w * 0.5) * lb.side - lb.padX;
    const frameCy = (box.y + box.h * 0.5) * lb.side - lb.padY;
    const boxW = box.w * lb.side;
    const boxH = box.h * lb.side;

    const wristX = (boxes[base + 4] * invScale + ax) * lb.side - lb.padX;
    const wristY = (boxes[base + 5] * invScale + ay) * lb.side - lb.padY;
    const midX = (boxes[base + 8] * invScale + ax) * lb.side - lb.padX;
    const midY = (boxes[base + 9] * invScale + ay) * lb.side - lb.padY;

    const rotation = rotationFromPoints(wristX, wristY, midX, midY);
    const [rcx, rcy] = shiftAlongRotatedY(frameCx, frameCy, rotation, -0.5, boxH);

    keptBoxes.push(box);
    rois.push({
      roi: { cx: rcx, cy: rcy, size: Math.max(boxW, boxH) * 2.6, rotation },
      detectionScore: candidates[c].prob,
    });
  }
  return rois;
}

function normalizeLandmarksForEmbedder(xs, ys, zs, out) {
  let minX = xs[0];
  let maxX = xs[0];
  let minY = ys[0];
  let maxY = ys[0];
  for (let i = 1; i < NUM_LANDMARKS; i++) {
    if (xs[i] < minX) minX = xs[i];
    if (xs[i] > maxX) maxX = xs[i];
    if (ys[i] < minY) minY = ys[i];
    if (ys[i] > maxY) maxY = ys[i];
  }
  const scale = Math.max(maxX - minX, maxY - minY) + 1e-5;
  const ox = xs[0];
  const oy = ys[0];
  const oz = zs[0];
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    out[i * 3] = (xs[i] - ox) / scale;
    out[i * 3 + 1] = (ys[i] - oy) / scale;
    out[i * 3 + 2] = (zs[i] - oz) / scale;
  }
}

function classifyGesture(rawScores, minConfidence) {
  const probs = new Float64Array(GESTURE_LABELS.length);
  let sum = 0;
  for (let i = 0; i < GESTURE_LABELS.length; i++) {
    probs[i] = rawScores[i];
    sum += probs[i];
  }
  if (sum < 0.99 || sum > 1.01) {
    let maxVal = probs[0];
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > maxVal) maxVal = probs[i];
    }
    sum = 0;
    for (let i = 0; i < probs.length; i++) {
      probs[i] = Math.exp(probs[i] - maxVal);
      sum += probs[i];
    }
    for (let i = 0; i < probs.length; i++) {
      probs[i] /= sum;
    }
  }

  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }
  const bestScore = probs[bestIdx];
  const allScores = {};
  for (let i = 0; i < GESTURE_LABELS.length; i++) {
    allScores[GESTURE_LABELS[i]] = probs[i];
  }
  const label = bestIdx === 0 || bestScore < minConfidence ? "None" : GESTURE_LABELS[bestIdx];
  return { gesture: label, gestureScore: bestScore, allGestureScores: allScores };
}

async function fetchWithProgress(url, onChunk) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${response.status})`);
  }
  const contentLength = Number(response.headers.get("content-length") || 0);
  if (!response.body) {
    const buf = new Uint8Array(await response.arrayBuffer());
    onChunk(buf.byteLength, contentLength || buf.byteLength);
    return buf;
  }

  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onChunk(loaded, contentLength);
  }
  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return combined;
}

export const FEATURE_DIM_192 = 192;

/**
 * Build canonical 192-d float32 feature vector matching `src/features.py`:
 *   [0:128]   128-d MediaPipe gesture_embedder embedding
 *   [128:191] 63-d wrist-centered, scale-normalized 3D world landmarks
 *   [191]     1-d handedness_right score
 */
export function buildFeatureVector192(embedding, worldLandmarks, handednessRight) {
  const out = new Float32Array(FEATURE_DIM_192);
  for (let i = 0; i < 128; i++) {
    out[i] = embedding[i];
  }

  const ox = worldLandmarks[0][0];
  const oy = worldLandmarks[0][1];
  const oz = worldLandmarks[0][2];
  let maxNorm = 0;
  const centered = new Float32Array(NUM_LANDMARKS * 3);
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    const cx = worldLandmarks[i][0] - ox;
    const cy = worldLandmarks[i][1] - oy;
    const cz = worldLandmarks[i][2] - oz;
    centered[i * 3] = cx;
    centered[i * 3 + 1] = cy;
    centered[i * 3 + 2] = cz;
    const norm = Math.hypot(cx, cy, cz);
    if (norm > maxNorm) maxNorm = norm;
  }
  const scale = maxNorm + 1e-5;
  for (let i = 0; i < NUM_LANDMARKS * 3; i++) {
    out[128 + i] = centered[i] / scale;
  }
  out[191] = handednessRight;
  return out;
}

export class WebGestureRecognizer {
  constructor() {
    this.anchors = generateSsdAnchors();
    this.sessions = null;
    this.cachedBuffers = null;
    this.provider = "wasm";
    this.inputNames = {};
    this.outputNames = {};

    // Optional custom trained LSL ONNX classifier (192-d input)
    this.customSession = null;
    this.customMeta = null;
    this.customInputName = null;
    this.customOutputName = null;

    // Pre-allocated typed buffers for zero-GC hot-path inference
    this.detectorBuf = new Float32Array(DETECTOR_INPUT_SIZE * DETECTOR_INPUT_SIZE * 3);
    this.cropBuf = new Float32Array(LANDMARK_INPUT_SIZE * LANDMARK_INPUT_SIZE * 3);
    this.embedHandBuf = new Float32Array(NUM_LANDMARKS * 3);
    this.embedWorldBuf = new Float32Array(NUM_LANDMARKS * 3);
    this.embedHandednessBuf = new Float32Array(1);
  }

  async load({ baseUrl = DEFAULT_HF_BASE_URL, provider = "wasm", onProgress = null } = {}) {
    if (!window.ort) {
      throw new Error("ONNX Runtime Web (window.ort) did not load.");
    }

    // Single-threaded SIMD WASM works without COOP/COEP headers (e.g., GitHub Pages).
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.wasmPaths =
      "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

    if (!this.cachedBuffers) {
      const progressState = MODEL_FILES.map((m) => ({
        loaded: 0,
        total: m.approxBytes,
      }));
      const emit = () => {
        if (!onProgress) return;
        const loaded = progressState.reduce((acc, s) => acc + s.loaded, 0);
        const total = progressState.reduce((acc, s) => acc + Math.max(s.total, s.loaded), 0);
        onProgress({ loaded, total, stage: "downloading" });
      };

      emit();
      const downloaded = await Promise.all(
        MODEL_FILES.map((m, idx) =>
          fetchWithProgress(`${baseUrl}/${m.file}`, (loaded, total) => {
            progressState[idx].loaded = loaded;
            if (total > 0) progressState[idx].total = total;
            emit();
          })
        )
      );

      this.cachedBuffers = {};
      MODEL_FILES.forEach((m, idx) => {
        this.cachedBuffers[m.key] = downloaded[idx];
      });
    }

    await this.initSessions(provider, onProgress);
  }

  async initSessions(provider = "wasm", onProgress = null) {
    if (!this.cachedBuffers) {
      throw new Error("Models have not been downloaded yet.");
    }
    if (this.sessions) {
      await Promise.all(Object.values(this.sessions).map((s) => s.release?.()));
      this.sessions = null;
    }

    const providers = provider === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
    if (onProgress) onProgress({ loaded: 1, total: 1, stage: "initializing" });

    const create = (buf) =>
      window.ort.InferenceSession.create(buf, { executionProviders: providers });

    const [detector, landmarks, embedder, classifier] = await Promise.all([
      create(this.cachedBuffers.detector),
      create(this.cachedBuffers.landmarks),
      create(this.cachedBuffers.embedder),
      create(this.cachedBuffers.classifier),
    ]);

    this.sessions = { detector, landmarks, embedder, classifier };
    this.provider = provider;
    this.inputNames = {
      detector: detector.inputNames[0],
      landmarks: landmarks.inputNames[0],
      classifier: classifier.inputNames[0],
    };
    this.outputNames = {
      detectorBoxes: detector.outputNames[0],
      detectorScores: detector.outputNames[1],
      landmarks: landmarks.outputNames[0],
      presence: landmarks.outputNames[1],
      handedness: landmarks.outputNames[2],
      world: landmarks.outputNames[3],
      embedding: embedder.outputNames[0],
      scores: classifier.outputNames[0],
    };
  }

  async loadCustomClassifier(onnxBytes, metadata) {
    if (!window.ort) throw new Error("ONNX Runtime Web is not ready.");
    if (!metadata || !Array.isArray(metadata.labels) || metadata.labels.length < 2) {
      throw new Error("Invalid custom model metadata.json (missing labels).");
    }
    await this.clearCustomClassifier();
    const session = await window.ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
    });
    this.customSession = session;
    this.customMeta = metadata;
    this.customInputName = session.inputNames[0];
    this.customOutputName = session.outputNames[0];
    return metadata;
  }

  async tryLoadCustomClassifierFromUrl(baseDir = "models") {
    try {
      const metaRes = await fetch(`${baseDir}/metadata.json`, { cache: "no-cache" });
      if (!metaRes.ok) return null;
      const meta = await metaRes.json();
      const onnxFile = meta.onnx_file || "lsl_classifier.onnx";
      const onnxRes = await fetch(`${baseDir}/${onnxFile}`, { cache: "no-cache" });
      if (!onnxRes.ok) return null;
      const onnxBytes = new Uint8Array(await onnxRes.arrayBuffer());
      return await this.loadCustomClassifier(onnxBytes, meta);
    } catch {
      return null;
    }
  }

  async clearCustomClassifier() {
    if (this.customSession) {
      await this.customSession.release?.();
    }
    this.customSession = null;
    this.customMeta = null;
    this.customInputName = null;
    this.customOutputName = null;
  }

  async recognizeImageData(
    imageData,
    {
      maxHands = 4,
      minDetectionConfidence = 0.5,
      minPresenceConfidence = 0.5,
      minGestureConfidence = 0.5,
    } = {}
  ) {
    if (!this.sessions) throw new Error("Recognizer is not loaded.");

    const { data: rgba, width, height } = imageData;
    const ort = window.ort;

    // Stage 1: Palm detector
    const lb = letterboxGeometry(width, height);
    sampleRgbaToTensorRgb(
      rgba,
      width,
      height,
      letterboxDestToSource(lb),
      DETECTOR_INPUT_SIZE,
      this.detectorBuf
    );

    const detTensor = new ort.Tensor("float32", this.detectorBuf, [
      1,
      DETECTOR_INPUT_SIZE,
      DETECTOR_INPUT_SIZE,
      3,
    ]);
    const detOut = await this.sessions.detector.run({
      [this.inputNames.detector]: detTensor,
    });
    const boxes = detOut[this.outputNames.detectorBoxes].data;
    const scores = detOut[this.outputNames.detectorScores].data;

    const rois = decodePalmRois(
      boxes,
      scores,
      this.anchors,
      minDetectionConfidence,
      maxHands,
      lb
    );

    const results = [];
    const side = LANDMARK_INPUT_SIZE;
    const cropCorners = [
      [0, 0],
      [side, 0],
      [side, side],
      [0, side],
    ];

    for (const { roi, detectionScore } of rois) {
      // Stage 2: Hand landmarks
      const cropToFrame = roiFrameToCrop(roi).inverted();
      sampleRgbaToTensorRgb(
        rgba,
        width,
        height,
        cropToFrame,
        LANDMARK_INPUT_SIZE,
        this.cropBuf
      );

      const cropTensor = new ort.Tensor("float32", this.cropBuf, [
        1,
        LANDMARK_INPUT_SIZE,
        LANDMARK_INPUT_SIZE,
        3,
      ]);
      const lmOut = await this.sessions.landmarks.run({
        [this.inputNames.landmarks]: cropTensor,
      });

      const presence = lmOut[this.outputNames.presence].data[0];
      if (presence < minPresenceConfidence) continue;

      const handednessRight = lmOut[this.outputNames.handedness].data[0];
      const rawLm = lmOut[this.outputNames.landmarks].data;
      const rawWorld = lmOut[this.outputNames.world].data;

      const px = new Float32Array(NUM_LANDMARKS);
      const py = new Float32Array(NUM_LANDMARKS);
      const pz = new Float32Array(NUM_LANDMARKS);
      const zScale = roi.size / side;
      const zToLongSide = Math.max(width, height) / width;

      const landmarksPx = new Array(NUM_LANDMARKS);
      const landmarksNorm = new Array(NUM_LANDMARKS);

      for (let i = 0; i < NUM_LANDMARKS; i++) {
        const [fx, fy] = cropToFrame.transformPoint(rawLm[i * 3], rawLm[i * 3 + 1]);
        const fz = rawLm[i * 3 + 2] * zScale;
        px[i] = fx;
        py[i] = fy;
        pz[i] = fz * zToLongSide;
        landmarksPx[i] = [fx, fy];
        landmarksNorm[i] = [fx / width, fy / height, fz / width];
      }

      const wx = new Float32Array(NUM_LANDMARKS);
      const wy = new Float32Array(NUM_LANDMARKS);
      const wz = new Float32Array(NUM_LANDMARKS);
      const worldLandmarks = new Array(NUM_LANDMARKS);
      for (let i = 0; i < NUM_LANDMARKS; i++) {
        wx[i] = rawWorld[i * 3];
        wy[i] = rawWorld[i * 3 + 1];
        wz[i] = rawWorld[i * 3 + 2];
        worldLandmarks[i] = [wx[i], wy[i], wz[i]];
      }

      // Stage 3: Gesture embedding
      normalizeLandmarksForEmbedder(px, py, pz, this.embedHandBuf);
      normalizeLandmarksForEmbedder(wx, wy, wz, this.embedWorldBuf);
      this.embedHandednessBuf[0] = handednessRight;

      const embOut = await this.sessions.embedder.run({
        hand: new ort.Tensor("float32", this.embedHandBuf, [1, NUM_LANDMARKS, 3]),
        handedness: new ort.Tensor("float32", this.embedHandednessBuf, [1, 1]),
        world_hand: new ort.Tensor("float32", this.embedWorldBuf, [1, NUM_LANDMARKS, 3]),
      });
      const embeddingTensor = embOut[this.outputNames.embedding];
      const embeddingCopy = Float32Array.from(embeddingTensor.data);

      // Stage 4a: Built-in MediaPipe canned gesture classifier
      const clsOut = await this.sessions.classifier.run({
        [this.inputNames.classifier]: embeddingTensor,
      });
      const rawGestureScores = clsOut[this.outputNames.scores].data;
      const { gesture, gestureScore, allGestureScores } = classifyGesture(
        rawGestureScores,
        minGestureConfidence
      );

      // Stage 4b: Optional custom trained LSL ONNX classifier (192-d feature vector)
      let customGesture = null;
      let customGestureDisplay = null;
      let customGestureScore = 0;
      let customAllScores = null;

      if (this.customSession && this.customMeta) {
        const feat192 = buildFeatureVector192(embeddingCopy, worldLandmarks, handednessRight);
        const customOut = await this.customSession.run({
          [this.customInputName]: new ort.Tensor("float32", feat192, [1, FEATURE_DIM_192]),
        });
        const probs = customOut[this.customOutputName].data;
        const labels = this.customMeta.labels;
        const displayMap = this.customMeta.display_names || {};

        let bestIdx = 0;
        customAllScores = {};
        for (let i = 0; i < labels.length; i++) {
          customAllScores[labels[i]] = probs[i];
          if (probs[i] > probs[bestIdx]) bestIdx = i;
        }
        customGestureScore = probs[bestIdx];
        if (customGestureScore >= minGestureConfidence) {
          customGesture = labels[bestIdx];
          customGestureDisplay = displayMap[customGesture] || customGesture;
        } else {
          customGesture = "None";
          customGestureDisplay = "No Match";
        }
      }

      const roiCornersPx = cropCorners.map(([cx, cy]) => cropToFrame.transformPoint(cx, cy));

      results.push({
        gesture,
        gestureScore,
        allGestureScores,
        customGesture,
        customGestureDisplay,
        customGestureScore,
        customAllScores,
        handedness: handednessRight > 0.5 ? "Right" : "Left",
        handednessRightScore: handednessRight,
        presence,
        detectionScore,
        landmarksNorm,
        landmarksPx,
        worldLandmarks,
        embedding: embeddingCopy,
        roiCornersPx,
      });
    }

    return results;
  }
}
