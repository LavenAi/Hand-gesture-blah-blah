/**
 * Minimal Web Audio API sound effects for Learn & Arcade modes.
 * Zero external audio assets; safe no-op if audio context is unavailable or muted.
 */

class SoundCues {
  constructor() {
    this.ctx = null;
    this.muted = false;
  }

  _ensure() {
    if (this.muted) return null;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  _tone(freq, duration, { type = "sine", gain = 0.08, delay = 0 } = {}) {
    const ctx = this._ensure();
    if (!ctx) return;
    const now = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const amp = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    amp.gain.setValueAtTime(0.0001, now);
    amp.gain.exponentialRampToValueAtTime(gain, now + 0.012);
    amp.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    osc.connect(amp);
    amp.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + duration + 0.02);
  }

  tick() {
    this._tone(520, 0.06, { type: "triangle", gain: 0.05 });
  }

  success() {
    this._tone(587.33, 0.11, { type: "sine", gain: 0.08, delay: 0 });
    this._tone(880.0, 0.16, { type: "sine", gain: 0.09, delay: 0.07 });
  }

  win() {
    this._tone(523.25, 0.1, { gain: 0.08, delay: 0 });
    this._tone(659.25, 0.1, { gain: 0.08, delay: 0.08 });
    this._tone(783.99, 0.18, { gain: 0.09, delay: 0.16 });
  }

  lose() {
    this._tone(340, 0.14, { type: "triangle", gain: 0.07, delay: 0 });
    this._tone(240, 0.2, { type: "triangle", gain: 0.07, delay: 0.11 });
  }

  draw() {
    this._tone(440, 0.12, { type: "triangle", gain: 0.06, delay: 0 });
    this._tone(440, 0.12, { type: "triangle", gain: 0.06, delay: 0.14 });
  }
}

export const soundCues = new SoundCues();
