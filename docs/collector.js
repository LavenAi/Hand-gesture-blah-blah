/**
 * CRISP-ML Phase 2 — Browser Lao Sign Language (LSL) Dataset Collector
 * + Instant In-Browser Cosine k-NN Prototype Classifier.
 *
 * Captures 128-d MediaPipe embeddings + 21x3 3D world landmarks + handedness
 * right from the user's webcam and exports clean JSON matching `ml/prepare_data.py`.
 */

import { buildFeatureVector192 } from "./recognizer.js";

const STORAGE_KEY = "hgs_lsl_dataset_v1";

export const DEFAULT_LSL_CLASSES = [
  { id: "lsl_ko", lao: "ກ", roman: "Ko", display: "ກ (Ko)" },
  { id: "lsl_kho_high", lao: "ຂ", roman: "Kho", display: "ຂ (Kho)" },
  { id: "lsl_kho_low", lao: "ຄ", roman: "Kho", display: "ຄ (Kho low)" },
  { id: "lsl_ngo", lao: "ງ", roman: "Ngo", display: "ງ (Ngo)" },
  { id: "lsl_cho", lao: "ຈ", roman: "Cho", display: "ຈ (Cho)" },
  { id: "lsl_so", lao: "ສ", roman: "So", display: "ສ (So)" },
  { id: "lsl_nyo", lao: "ຍ", roman: "Nyo", display: "ຍ (Nyo)" },
  { id: "lsl_do", lao: "ດ", roman: "Do", display: "ດ (Do)" },
  { id: "lsl_to", lao: "ຕ", roman: "To", display: "ຕ (To)" },
  { id: "lsl_no", lao: "ນ", roman: "No", display: "ນ (No)" },
  { id: "lsl_sabaidee", lao: "ສະບາຍດີ", roman: "Sabaidee", display: "ສະບາຍດີ (Hello)" },
  { id: "lsl_khopchai", lao: "ຂອບໃຈ", roman: "Khopchai", display: "ຂອບໃຈ (Thanks)" },
  { id: "lsl_dee", lao: "ດີ", roman: "Dee", display: "ດີ (Good)" },
  { id: "lsl_hak", lao: "ຮັກ", roman: "Hak", display: "ຮັກ (Love)" },
];

function cosineSimilarity(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? dot / denom : 0;
}

export class LslDatasetCollector {
  constructor() {
    this.classes = DEFAULT_LSL_CLASSES.map((c) => ({ ...c }));
    this.samples = [];
    this.signerId = "signer_01";
    this.activeClassId = this.classes[0].id;
    this.burstRemaining = 0;
    this.burstTotal = 0;
    this.livePreview = false;
    this._featureCache = [];
    this._loadFromStorage();
  }

  _loadFromStorage() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (Array.isArray(saved.classes) && saved.classes.length > 0) {
        this.classes = saved.classes;
      }
      if (Array.isArray(saved.samples)) {
        this.samples = saved.samples;
      }
      if (typeof saved.signerId === "string" && saved.signerId.trim()) {
        this.signerId = saved.signerId.trim();
      }
      if (this.classes.some((c) => c.id === saved.activeClassId)) {
        this.activeClassId = saved.activeClassId;
      }
      this._rebuildCache();
    } catch {
      // Ignore corrupt/blocked storage
    }
  }

  _saveToStorage() {
    try {
      window.localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          classes: this.classes,
          samples: this.samples,
          signerId: this.signerId,
          activeClassId: this.activeClassId,
        })
      );
    } catch {
      // Storage may exceed quota on very large datasets; JSON export still holds everything in memory
    }
  }

  _rebuildCache() {
    this._featureCache = this.samples.map((s) => ({
      label: s.label,
      displayName: s.display_name || s.label,
      vec: buildFeatureVector192(s.embedding, s.world_landmarks, s.handedness_right),
    }));
  }

  getActiveClass() {
    return this.classes.find((c) => c.id === this.activeClassId) || this.classes[0];
  }

  setSignerId(id) {
    this.signerId = (id || "signer_01").trim() || "signer_01";
    this._saveToStorage();
  }

  setActiveClass(classId) {
    if (this.classes.some((c) => c.id === classId)) {
      this.activeClassId = classId;
      this._saveToStorage();
    }
  }

  addCustomClass(laoText, romanText) {
    const lao = (laoText || "").trim();
    const roman = (romanText || "").trim();
    if (!lao && !roman) return null;
    const baseSlug = (roman || lao)
      .toLowerCase()
      .replace(/[^a-z0-9\u0e80-\u0eff]+/g, "_")
      .replace(/^_|_$/g, "");
    const id = `lsl_${baseSlug || Date.now()}`;
    const display = lao && roman ? `${lao} (${roman})` : lao || roman;
    if (!this.classes.some((c) => c.id === id)) {
      this.classes.push({ id, lao: lao || roman, roman: roman || lao, display });
    }
    this.activeClassId = id;
    this._saveToStorage();
    return id;
  }

  recordHand(hand) {
    if (!hand || !hand.embedding || !hand.worldLandmarks) return false;
    const cls = this.getActiveClass();
    const sample = {
      label: cls.id,
      display_name: cls.display,
      signer_id: this.signerId,
      timestamp: new Date().toISOString(),
      handedness_right: Number(hand.handednessRightScore),
      world_landmarks: hand.worldLandmarks.map((p) => [
        Number(p[0].toFixed(5)),
        Number(p[1].toFixed(5)),
        Number(p[2].toFixed(5)),
      ]),
      embedding: Array.from(hand.embedding, (v) => Number(v.toFixed(5))),
    };
    this.samples.push(sample);
    this._featureCache.push({
      label: sample.label,
      displayName: sample.display_name,
      vec: buildFeatureVector192(sample.embedding, sample.world_landmarks, sample.handedness_right),
    });
    this._saveToStorage();
    return true;
  }

  startBurst(count = 30) {
    this.burstTotal = count;
    this.burstRemaining = count;
  }

  stopBurst() {
    this.burstRemaining = 0;
  }

  undoLast() {
    if (this.samples.length === 0) return false;
    this.samples.pop();
    this._featureCache.pop();
    this._saveToStorage();
    return true;
  }

  clearClass(classId) {
    this.samples = this.samples.filter((s) => s.label !== classId);
    this._rebuildCache();
    this._saveToStorage();
  }

  clearAll() {
    this.samples = [];
    this._featureCache = [];
    this.burstRemaining = 0;
    this._saveToStorage();
  }

  getClassCounts() {
    const counts = new Map();
    for (const c of this.classes) counts.set(c.id, 0);
    for (const s of this.samples) {
      counts.set(s.label, (counts.get(s.label) || 0) + 1);
    }
    return counts;
  }

  exportPayload() {
    return {
      schema_version: 1,
      dataset_type: "browser_webcam_lsl",
      created_at: new Date().toISOString(),
      total_samples: this.samples.length,
      classes: this.classes,
      samples: this.samples,
    };
  }

  importPayload(payload) {
    const rows = Array.isArray(payload?.samples) ? payload.samples : [];
    let added = 0;
    for (const row of rows) {
      if (!row?.label || !Array.isArray(row.embedding) || !Array.isArray(row.world_landmarks)) {
        continue;
      }
      if (!this.classes.some((c) => c.id === row.label)) {
        this.classes.push({
          id: row.label,
          lao: row.display_name || row.label,
          roman: row.label,
          display: row.display_name || row.label,
        });
      }
      this.samples.push(row);
      added++;
    }
    this._rebuildCache();
    this._saveToStorage();
    return added;
  }

  /**
   * Instant client-side cosine k-NN prediction on recorded samples so users can
   * sanity-check their newly collected Lao signs before exporting to Python training.
   */
  predictLiveKnn(hand, k = 5) {
    if (!hand || this._featureCache.length < 2) return null;
    const distinctLabels = new Set(this._featureCache.map((item) => item.label));
    if (distinctLabels.size < 2) return null;

    const q = buildFeatureVector192(hand.embedding, hand.worldLandmarks, hand.handednessRightScore);
    const scored = this._featureCache.map((item) => ({
      label: item.label,
      displayName: item.displayName,
      sim: cosineSimilarity(q, item.vec),
    }));
    scored.sort((a, b) => b.sim - a.sim);

    const topK = scored.slice(0, Math.min(k, scored.length));
    const votes = new Map();
    const names = new Map();
    let totalWeight = 0;
    for (const item of topK) {
      const w = Math.max(0.001, (item.sim + 1) * 0.5);
      votes.set(item.label, (votes.get(item.label) || 0) + w);
      names.set(item.label, item.displayName);
      totalWeight += w;
    }

    let bestLabel = null;
    let bestWeight = -1;
    for (const [lbl, w] of votes.entries()) {
      if (w > bestWeight) {
        bestWeight = w;
        bestLabel = lbl;
      }
    }
    return {
      label: bestLabel,
      displayName: names.get(bestLabel) || bestLabel,
      confidence: totalWeight > 0 ? bestWeight / totalWeight : 0,
      topSimilarity: topK[0].sim,
    };
  }
}
