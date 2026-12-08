/**
 * Pure state machines for Learn Mode (Sign Coach) and Arcade Mode
 * (Gesture Reflex Blitz + Rock-Paper-Scissors).
 */

import { SIGN_CATALOG, evaluateBestHandForSign } from "./signs.js";

const STORAGE_KEYS = {
  mastered: "hgs_mastered_signs_v1",
  reflexBest: "hgs_reflex_best_v1",
  rpsStats: "hgs_rps_stats_v1",
};

function readJson(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function writeJson(key, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota / private-mode errors
  }
}

/* ============================================================================
 * 1. Learn Mode — Sign-Language Practice Coach
 * ========================================================================== */

export class LearnSession {
  constructor({ holdMs = 650 } = {}) {
    this.holdMs = holdMs;
    this.signIndex = 0;
    this.holdElapsedMs = 0;
    this.completedLock = false;
    this.streak = 0;
    this.mastered = new Set(readJson(STORAGE_KEYS.mastered, []));
  }

  get currentSign() {
    return SIGN_CATALOG[this.signIndex];
  }

  selectSign(index) {
    this.signIndex = (index + SIGN_CATALOG.length) % SIGN_CATALOG.length;
    this.holdElapsedMs = 0;
    this.completedLock = false;
  }

  next() {
    this.selectSign(this.signIndex + 1);
  }

  prev() {
    this.selectSign(this.signIndex - 1);
  }

  resetProgress() {
    this.mastered.clear();
    this.streak = 0;
    this.holdElapsedMs = 0;
    this.completedLock = false;
    writeJson(STORAGE_KEYS.mastered, []);
  }

  /**
   * Update coaching state on each frame or static image check.
   * For static images (`isStatic = true`), an instant match completes the sign directly.
   */
  update(hands, dtMs, { isStatic = false } = {}) {
    const sign = this.currentSign;
    const { hand, evaluation } = evaluateBestHandForSign(hands, sign);

    let justMastered = false;
    if (evaluation.matched) {
      if (!this.completedLock) {
        this.holdElapsedMs = isStatic
          ? this.holdMs
          : Math.min(this.holdMs, this.holdElapsedMs + dtMs);
        if (this.holdElapsedMs >= this.holdMs) {
          this.completedLock = true;
          this.streak += 1;
          this.mastered.add(sign.id);
          writeJson(STORAGE_KEYS.mastered, [...this.mastered]);
          justMastered = true;
        }
      }
    } else {
      this.holdElapsedMs = isStatic ? 0 : Math.max(0, this.holdElapsedMs - dtMs * 1.6);
      this.completedLock = false;
    }

    return {
      sign,
      hand,
      evaluation,
      holdProgress: Math.min(1, this.holdElapsedMs / this.holdMs),
      justMastered,
      masteredCount: this.mastered.size,
      totalSigns: SIGN_CATALOG.length,
      streak: this.streak,
    };
  }
}

/* ============================================================================
 * 2. Arcade Mode A — Gesture Reflex (45s Blitz)
 * ========================================================================== */

const REFLEX_POOL = SIGN_CATALOG.filter((s) =>
  ["asl_v", "asl_d", "asl_a", "asl_b", "thumb_up", "asl_l", "asl_y", "asl_ily"].includes(s.id)
);

export class ReflexGame {
  constructor({ durationMs = 45000, holdMs = 320 } = {}) {
    this.durationMs = durationMs;
    this.holdMs = holdMs;
    this.bestScore = Number(readJson(STORAGE_KEYS.reflexBest, 0)) || 0;
    this.reset();
  }

  reset() {
    this.phase = "idle"; // idle | playing | finished
    this.remainingMs = this.durationMs;
    this.score = 0;
    this.hits = 0;
    this.streak = 0;
    this.bestStreak = 0;
    this.reactionSamples = [];
    this.target = REFLEX_POOL[0];
    this.targetStartedAt = 0;
    this.holdElapsedMs = 0;
  }

  start(nowMs) {
    this.reset();
    this.phase = "playing";
    this._pickNextTarget(nowMs);
  }

  stop() {
    this.phase = "idle";
    this.holdElapsedMs = 0;
  }

  skip(nowMs) {
    if (this.phase !== "playing") return;
    this.streak = 0;
    this.holdElapsedMs = 0;
    this._pickNextTarget(nowMs);
  }

  _pickNextTarget(nowMs) {
    const candidates = REFLEX_POOL.filter((s) => !this.target || s.id !== this.target.id);
    this.target = candidates[Math.floor(Math.random() * candidates.length)];
    this.targetStartedAt = nowMs;
    this.holdElapsedMs = 0;
  }

  get multiplier() {
    return Math.min(4, 1 + Math.floor(this.streak / 3));
  }

  get avgReactionMs() {
    if (this.reactionSamples.length === 0) return null;
    const sum = this.reactionSamples.reduce((a, b) => a + b, 0);
    return Math.round(sum / this.reactionSamples.length);
  }

  update(hands, dtMs, nowMs, { isStatic = false } = {}) {
    if (this.phase !== "playing") {
      return { phase: this.phase, scored: false, finished: false, holdProgress: 0 };
    }

    if (!isStatic) {
      this.remainingMs = Math.max(0, this.remainingMs - dtMs);
      if (this.remainingMs <= 0) {
        this.phase = "finished";
        if (this.score > this.bestScore) {
          this.bestScore = this.score;
          writeJson(STORAGE_KEYS.reflexBest, this.bestScore);
        }
        return { phase: "finished", scored: false, finished: true, holdProgress: 0 };
      }
    }

    const { evaluation } = evaluateBestHandForSign(hands, this.target);
    let scored = false;

    if (evaluation.matched) {
      this.holdElapsedMs = isStatic
        ? this.holdMs
        : Math.min(this.holdMs, this.holdElapsedMs + dtMs);
      if (this.holdElapsedMs >= this.holdMs) {
        this.hits += 1;
        this.streak += 1;
        this.bestStreak = Math.max(this.bestStreak, this.streak);
        this.score += 100 * this.multiplier;
        if (!isStatic && this.targetStartedAt > 0) {
          this.reactionSamples.push(nowMs - this.targetStartedAt);
        }
        if (this.score > this.bestScore) {
          this.bestScore = this.score;
          writeJson(STORAGE_KEYS.reflexBest, this.bestScore);
        }
        scored = true;
        this._pickNextTarget(nowMs);
      }
    } else {
      this.holdElapsedMs = isStatic ? 0 : Math.max(0, this.holdElapsedMs - dtMs * 2);
    }

    return {
      phase: this.phase,
      scored,
      finished: false,
      holdProgress: Math.min(1, this.holdElapsedMs / this.holdMs),
      evaluation,
    };
  }
}

/* ============================================================================
 * 3. Arcade Mode B — Rock · Paper · Scissors vs AI
 * ========================================================================== */

export const RPS_MOVES = {
  rock: { id: "rock", label: "Rock", emoji: "✊", signId: "asl_a", beats: "scissors" },
  paper: { id: "paper", label: "Paper", emoji: "🖐️", signId: "asl_b", beats: "rock" },
  scissors: { id: "scissors", label: "Scissors", emoji: "✌️", signId: "asl_v", beats: "paper" },
};

const RPS_LIST = [RPS_MOVES.rock, RPS_MOVES.paper, RPS_MOVES.scissors];

export function detectRpsMove(hands) {
  if (!hands || hands.length === 0) return null;
  for (const move of RPS_LIST) {
    const sign = SIGN_CATALOG.find((s) => s.id === move.signId);
    const { evaluation } = evaluateBestHandForSign(hands, sign);
    if (evaluation.matched) return move;
  }
  return null;
}

export class RpsGame {
  constructor() {
    this.stats = readJson(STORAGE_KEYS.rpsStats, { wins: 0, losses: 0, draws: 0 });
    this.phase = "idle"; // idle | countdown | result
    this.countdownMs = 0;
    this.lastSecond = 0;
    this.playerMove = null;
    this.aiMove = null;
    this.outcome = null; // win | lose | draw | none
  }

  startRound() {
    this.phase = "countdown";
    this.countdownMs = 3000;
    this.lastSecond = 3;
    this.playerMove = null;
    this.aiMove = null;
    this.outcome = null;
  }

  resetStats() {
    this.stats = { wins: 0, losses: 0, draws: 0 };
    writeJson(STORAGE_KEYS.rpsStats, this.stats);
  }

  /**
   * Resolve a round immediately against whatever hand is currently visible
   * (useful for both countdown end AND testing on static sample images).
   */
  resolve(hands) {
    const playerMove = detectRpsMove(hands);
    const aiMove = RPS_LIST[Math.floor(Math.random() * RPS_LIST.length)];
    this.playerMove = playerMove;
    this.aiMove = aiMove;
    this.phase = "result";

    if (!playerMove) {
      this.outcome = "none";
      return this.outcome;
    }
    if (playerMove.id === aiMove.id) {
      this.outcome = "draw";
      this.stats.draws += 1;
    } else if (playerMove.beats === aiMove.id) {
      this.outcome = "win";
      this.stats.wins += 1;
    } else {
      this.outcome = "lose";
      this.stats.losses += 1;
    }
    writeJson(STORAGE_KEYS.rpsStats, this.stats);
    return this.outcome;
  }

  update(hands, dtMs) {
    const liveMove = detectRpsMove(hands);
    if (this.phase !== "countdown") {
      return { phase: this.phase, liveMove, ticked: false, resolved: false };
    }

    this.countdownMs = Math.max(0, this.countdownMs - dtMs);
    const sec = Math.ceil(this.countdownMs / 1000);
    let ticked = false;
    if (sec > 0 && sec < this.lastSecond) {
      this.lastSecond = sec;
      ticked = true;
    }

    if (this.countdownMs <= 0) {
      this.resolve(hands);
      return { phase: "result", liveMove, ticked: false, resolved: true, outcome: this.outcome };
    }
    return { phase: "countdown", liveMove, countdownSec: sec, ticked, resolved: false };
  }
}
