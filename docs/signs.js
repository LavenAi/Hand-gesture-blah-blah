/**
 * 3D world-landmark finger posture analyzer & ASL / Gesture Sign Catalog.
 *
 * Pure logic with zero DOM dependencies so the exact same rules and catalog
 * can later be mirrored in the Python desktop companion.
 */

const FINGER_JOINTS = [
  { name: "index", label: "Index", mcp: 5, pip: 6, tip: 8 },
  { name: "middle", label: "Middle", mcp: 9, pip: 10, tip: 12 },
  { name: "ring", label: "Ring", mcp: 13, pip: 14, tip: 16 },
  { name: "pinky", label: "Pinky", mcp: 17, pip: 18, tip: 20 },
];

function dist3(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.hypot(dx, dy, dz);
}

function angleCos3(a, b, c) {
  const ux = a[0] - b[0];
  const uy = a[1] - b[1];
  const uz = a[2] - b[2];
  const vx = c[0] - b[0];
  const vy = c[1] - b[1];
  const vz = c[2] - b[2];
  const nu = Math.hypot(ux, uy, uz);
  const nv = Math.hypot(vx, vy, vz);
  if (nu < 1e-8 || nv < 1e-8) return 0;
  return (ux * vx + uy * vy + uz * vz) / (nu * nv);
}

/**
 * Analyze a detected hand's 21 3D world landmarks into normalized finger states.
 * Thresholds calibrated directly against `anira-project/mediapipe-gesture-recognizer`.
 */
export function analyzeHandPosture(hand) {
  const w = hand.worldLandmarks;
  const n = hand.landmarksNorm;

  const palmLen = dist3(w[0], w[9]) || 1e-5;
  const palmWidth = dist3(w[5], w[17]) || 1e-5;

  const thumbDistPinkyRatio = dist3(w[4], w[17]) / palmWidth;
  const thumbCosIp = angleCos3(w[2], w[3], w[4]);
  const thumbExtended = thumbDistPinkyRatio > 1.25 && thumbCosIp < -0.6;
  const thumbUpward = n[4][1] < n[2][1] - 0.04;
  const thumbIndexPinch = dist3(w[4], w[8]) / palmLen < 0.44;

  const fingers = { thumb: thumbExtended };
  for (const f of FINGER_JOINTS) {
    const ratio = dist3(w[0], w[f.tip]) / (dist3(w[0], w[f.pip]) || 1e-5);
    const cosPip = angleCos3(w[f.mcp], w[f.pip], w[f.tip]);
    fingers[f.name] = ratio > 1.12 && cosPip < -0.45;
  }

  return {
    fingers,
    thumbUpward,
    thumbIndexPinch,
    neuralGesture: hand.gesture,
    neuralScore: hand.gestureScore,
  };
}

/**
 * 10-sign MVP catalog combining MediaPipe neural gestures + 3D finger posture rules.
 * `expectedFingers`: true = extend, false = curl, null = optional/relaxed.
 */
export const SIGN_CATALOG = [
  {
    id: "asl_v",
    title: "ASL V · Victory",
    shortName: "Victory / V",
    category: "ASL Letter",
    emoji: "✌️",
    sampleId: "victory",
    instruction: "Extend your index and middle fingers in a V; curl ring and pinky.",
    expectedFingers: { thumb: false, index: true, middle: true, ring: false, pinky: false },
    neuralMatch: "Victory",
    checkExtra: null,
  },
  {
    id: "asl_d",
    title: "ASL D · Number 1",
    shortName: "Pointing Up / D",
    category: "ASL Letter",
    emoji: "☝️",
    sampleId: "pointing_up",
    instruction: "Point your index finger straight up; curl middle, ring, and pinky.",
    expectedFingers: { thumb: false, index: true, middle: false, ring: false, pinky: false },
    neuralMatch: "Pointing_Up",
    checkExtra: null,
  },
  {
    id: "asl_a",
    title: "ASL A · Closed Fist",
    shortName: "Closed Fist / A",
    category: "ASL Letter",
    emoji: "✊",
    sampleId: "fist",
    instruction: "Curl all four fingers into a tight fist with your thumb resting along the side.",
    expectedFingers: { thumb: false, index: false, middle: false, ring: false, pinky: false },
    neuralMatch: "Closed_Fist",
    checkExtra: null,
  },
  {
    id: "asl_b",
    title: "ASL 5 · Open Palm",
    shortName: "Open Palm / 5",
    category: "ASL Handshape",
    emoji: "🖐️",
    sampleId: "right_hands",
    instruction: "Open your hand wide with all four fingers and thumb extended.",
    expectedFingers: { thumb: true, index: true, middle: true, ring: true, pinky: true },
    neuralMatch: "Open_Palm",
    checkExtra: null,
  },
  {
    id: "thumb_up",
    title: "Thumbs Up · Good",
    shortName: "Thumb Up",
    category: "Common Sign",
    emoji: "👍",
    sampleId: "thumb_up",
    instruction: "Make a fist and point your thumb straight upward.",
    expectedFingers: { thumb: true, index: false, middle: false, ring: false, pinky: false },
    neuralMatch: "Thumb_Up",
    checkExtra: (posture) => ({
      ok: posture.thumbUpward,
      hint: "Point your thumb upward",
    }),
  },
  {
    id: "asl_l",
    title: "ASL L",
    shortName: "ASL L",
    category: "ASL Letter",
    emoji: "👆",
    sampleId: null,
    instruction: "Extend your thumb out to the side and index finger up to form an L.",
    expectedFingers: { thumb: true, index: true, middle: false, ring: false, pinky: false },
    neuralMatch: null,
    checkExtra: null,
  },
  {
    id: "asl_w",
    title: "ASL W · Number 3",
    shortName: "ASL W / 3",
    category: "ASL Letter",
    emoji: "3️⃣",
    sampleId: null,
    instruction: "Raise your index, middle, and ring fingers; tuck thumb and pinky.",
    expectedFingers: { thumb: false, index: true, middle: true, ring: true, pinky: false },
    neuralMatch: null,
    checkExtra: null,
  },
  {
    id: "asl_y",
    title: "ASL Y · Call Me",
    shortName: "ASL Y",
    category: "ASL Letter",
    emoji: "🤙",
    sampleId: null,
    instruction: "Extend your thumb and pinky outward; curl index, middle, and ring.",
    expectedFingers: { thumb: true, index: false, middle: false, ring: false, pinky: true },
    neuralMatch: null,
    checkExtra: null,
  },
  {
    id: "asl_ily",
    title: "ASL I Love You",
    shortName: "I Love You",
    category: "Common Sign",
    emoji: "🤟",
    sampleId: null,
    instruction: "Extend thumb, index, and pinky together while curling middle and ring.",
    expectedFingers: { thumb: true, index: true, middle: false, ring: false, pinky: true },
    neuralMatch: "ILoveYou",
    checkExtra: null,
  },
  {
    id: "asl_f",
    title: "ASL F · OK Sign",
    shortName: "ASL F / OK",
    category: "ASL Letter",
    emoji: "👌",
    sampleId: null,
    instruction: "Touch your thumb and index fingertips together; raise middle, ring, and pinky.",
    expectedFingers: { thumb: null, index: null, middle: true, ring: true, pinky: true },
    neuralMatch: null,
    checkExtra: (posture) => ({
      ok: posture.thumbIndexPinch,
      hint: "Touch thumb and index tips together",
    }),
  },
];

const FINGER_ORDER = [
  { key: "thumb", label: "Thumb" },
  { key: "index", label: "Index" },
  { key: "middle", label: "Middle" },
  { key: "ring", label: "Ring" },
  { key: "pinky", label: "Pinky" },
];

/**
 * Evaluate a detected hand against a target sign from SIGN_CATALOG.
 * Returns match boolean, accuracy score [0..1], per-finger checklist, and actionable hint.
 */
export function evaluateSign(hand, sign) {
  if (!hand) {
    return {
      matched: false,
      accuracy: 0,
      checks: FINGER_ORDER.map((f) => ({
        key: f.key,
        label: f.label,
        state: "idle",
        expected: sign.expectedFingers[f.key],
      })),
      hint: "Show one hand clearly to the camera",
    };
  }

  const posture = analyzeHandPosture(hand);
  const neuralMatched = Boolean(
    sign.neuralMatch &&
      posture.neuralGesture === sign.neuralMatch &&
      posture.neuralScore >= 0.55
  );

  let totalChecks = 0;
  let passedChecks = 0;
  const mismatchHints = [];

  const checks = FINGER_ORDER.map(({ key, label }) => {
    const expected = sign.expectedFingers[key];
    if (expected === null) {
      return { key, label, state: "optional", expected };
    }
    totalChecks++;
    const actual = posture.fingers[key];
    const ok = actual === expected || neuralMatched;
    if (ok) {
      passedChecks++;
      return { key, label, state: "pass", expected };
    }
    mismatchHints.push(expected ? `Extend ${label.toLowerCase()}` : `Curl ${label.toLowerCase()}`);
    return { key, label, state: "fail", expected };
  });

  let extraOk = true;
  if (sign.checkExtra) {
    totalChecks++;
    const extra = sign.checkExtra(posture);
    extraOk = extra.ok || neuralMatched;
    if (extraOk) {
      passedChecks++;
    } else {
      mismatchHints.unshift(extra.hint);
    }
  }

  const allGeometryOk = passedChecks === totalChecks && extraOk;
  const matched = neuralMatched || allGeometryOk;
  const accuracy = totalChecks > 0 ? passedChecks / totalChecks : matched ? 1 : 0;

  let hint = "Great form — hold steady!";
  if (!matched) {
    hint = mismatchHints.slice(0, 2).join(" · ") || sign.instruction;
  }

  return { matched, accuracy, checks, hint };
}

/**
 * Evaluate multiple hands and return the best matching hand result for a target sign.
 */
export function evaluateBestHandForSign(hands, sign) {
  if (!hands || hands.length === 0) {
    return { hand: null, evaluation: evaluateSign(null, sign) };
  }
  let bestHand = hands[0];
  let bestEval = evaluateSign(hands[0], sign);
  for (let i = 1; i < hands.length; i++) {
    const ev = evaluateSign(hands[i], sign);
    if ((ev.matched && !bestEval.matched) || ev.accuracy > bestEval.accuracy) {
      bestHand = hands[i];
      bestEval = ev;
    }
  }
  return { hand: bestHand, evaluation: bestEval };
}
