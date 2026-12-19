// TensionScope — صاحب الفكرة: مدحت زهران (Medhat Zahran) — جميع الحقوق محفوظة © 2026
// TensionScope — pure measurement helpers (no DOM, no network).
// These functions only describe signals (pitch, pauses, motion).
// They never decide whether a person is lying: that is not measurable here.

/** Root-mean-square level of a Float32 audio buffer, 0..1-ish. */
export function rmsLevel(buffer) {
  if (!buffer || buffer.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < buffer.length; i++) sum += buffer[i] * buffer[i];
  return Math.sqrt(sum / buffer.length);
}

/**
 * Estimate fundamental frequency (pitch) in Hz by autocorrelation.
 * Returns 0 when the signal is too quiet or no clear period is found.
 * Range limited to a human-voice band (70–400 Hz by default).
 */
export function estimatePitch(buffer, sampleRate, minHz = 70, maxHz = 400) {
  if (!buffer || buffer.length < 512 || !sampleRate) return 0;
  if (rmsLevel(buffer) < 0.01) return 0;

  const minLag = Math.floor(sampleRate / maxHz);
  const maxLag = Math.min(Math.ceil(sampleRate / minHz), buffer.length - 1);

  // Normalized autocorrelation over the lag range.
  let bestLag = -1;
  let bestCorr = 0;
  let energy = 0;
  for (let i = 0; i < buffer.length; i++) energy += buffer[i] * buffer[i];
  if (energy === 0) return 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let corr = 0;
    const n = buffer.length - lag;
    for (let i = 0; i < n; i++) corr += buffer[i] * buffer[i + lag];
    corr /= energy;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }
  if (bestLag <= 0 || bestCorr < 0.35) return 0;

  // Parabolic interpolation around the peak for a finer estimate.
  const corrAt = (lag) => {
    let c = 0;
    const n = buffer.length - lag;
    for (let i = 0; i < n; i++) c += buffer[i] * buffer[i + lag];
    return c / energy;
  };
  let shift = 0;
  if (bestLag > minLag && bestLag < maxLag) {
    const a = corrAt(bestLag - 1);
    const b = corrAt(bestLag);
    const c = corrAt(bestLag + 1);
    const denom = a - 2 * b + c;
    if (denom !== 0) shift = 0.5 * (a - c) / denom;
  }
  return sampleRate / (bestLag + shift);
}

/**
 * Tracks pauses in speech from a stream of level samples.
 * A pause = level below threshold for at least minPauseMs,
 * after speech has been heard at least once.
 */
export class PauseTracker {
  constructor({ threshold = 0.02, minPauseMs = 350 } = {}) {
    this.threshold = threshold;
    this.minPauseMs = minPauseMs;
    this.reset();
  }
  reset() {
    this.heardSpeech = false;
    this.silentSince = null;
    this.pauseCount = 0;
    this.totalPauseMs = 0;
    this.currentPauseMs = 0;
    this.speechMs = 0;
    this.lastT = null;
    this.inPause = false;
  }
  /** Feed one sample. tMs: timestamp in ms. Returns true if currently in a counted pause. */
  update(level, tMs) {
    const dt = this.lastT === null ? 0 : Math.max(0, tMs - this.lastT);
    this.lastT = tMs;
    const speaking = level >= this.threshold;
    if (speaking) {
      this.heardSpeech = true;
      this.speechMs += dt;
      if (this.inPause) {
        this.totalPauseMs += this.currentPauseMs;
        this.currentPauseMs = 0;
        this.inPause = false;
      }
      this.silentSince = null;
    } else if (this.heardSpeech) {
      if (this.silentSince === null) this.silentSince = tMs;
      const silentFor = tMs - this.silentSince;
      if (silentFor >= this.minPauseMs) {
        if (!this.inPause) {
          this.inPause = true;
          this.pauseCount += 1;
        }
        this.currentPauseMs = silentFor;
      }
    }
    return this.inPause;
  }
  get totalPauseMsWithCurrent() {
    return this.totalPauseMs + (this.inPause ? this.currentPauseMs : 0);
  }
}

/** Coefficient of variation (std/mean); 0 for empty/flat series. */
export function variability(values) {
  const v = values.filter((x) => Number.isFinite(x) && x > 0);
  if (v.length < 3) return 0;
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  if (mean === 0) return 0;
  const variance = v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length;
  return Math.sqrt(variance) / mean;
}

const clamp01 = (x) => Math.min(1, Math.max(0, x));

/**
 * Approximate "tension" index 0..100 for educational display only.
 * It mixes how much the voice pitch moves, how much of the time is
 * pauses, and how much the face/frame moves. It is NOT a lie score
 * and has no validated accuracy — the UI labels it as approximate.
 */
export function tensionIndex({ pitchVariability = 0, pauseRatio = 0, motion = 0, levelVariability = 0 } = {}) {
  const score =
    clamp01(pitchVariability / 0.35) * 40 +
    clamp01(pauseRatio / 0.45) * 25 +
    clamp01(motion / 0.25) * 20 +
    clamp01(levelVariability / 0.9) * 15;
  return Math.round(clamp01(score / 100) * 100);
}

/** Mean absolute difference between two grayscale frames, 0..1. */
export function frameMotion(prev, curr) {
  if (!prev || !curr || prev.length !== curr.length || prev.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < prev.length; i++) sum += Math.abs(curr[i] - prev[i]);
  return sum / prev.length / 255;
}

/**
 * Transparent, declared formula deriving a 0..100 "face tension" display
 * value from REAL MediaPipe Face Landmarker blendshape scores (0..1 each).
 * The blendshapes are genuine model outputs; this weighted sum is our
 * educational interpretation, not a model output and not a lie score.
 *
 * faceTension = 100 * (
 *   0.30 * avg(browDownLeft, browDownRight)      // brows pulled down
 * + 0.15 * browInnerUp                            // inner brows raised
 * + 0.20 * avg(mouthPressLeft, mouthPressRight)  // lips pressed
 * + 0.15 * avg(noseSneerLeft, noseSneerRight)    // nose wrinkled
 * + 0.10 * jawOpen                                // jaw dropped/open
 * + 0.10 * avg(eyeBlinkLeft, eyeBlinkRight)      // blinking
 * )
 */
export function faceTensionFromBlendshapes(scores) {
  if (!scores) return 0;
  const g = (name) => {
    const v = scores[name];
    return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
  };
  const avg = (a, b) => (g(a) + g(b)) / 2;
  const value =
    0.30 * avg('browDownLeft', 'browDownRight') +
    0.15 * g('browInnerUp') +
    0.20 * avg('mouthPressLeft', 'mouthPressRight') +
    0.15 * avg('noseSneerLeft', 'noseSneerRight') +
    0.10 * g('jawOpen') +
    0.10 * avg('eyeBlinkLeft', 'eyeBlinkRight');
  return Math.round(Math.min(1, Math.max(0, value)) * 100);
}

/** Blendshapes we surface in the UI, with Arabic labels. */
export const KEY_BLENDSHAPES = [
  ['browDownLeft', 'حاجب شمال نازل'],
  ['browDownRight', 'حاجب يمين نازل'],
  ['browInnerUp', 'الحواجب مرفوعة من جوه'],
  ['eyeBlinkLeft', 'رمش شمال'],
  ['eyeBlinkRight', 'رمش يمين'],
  ['eyeWideLeft', 'عين شمال مفتوحة واسع'],
  ['eyeWideRight', 'عين يمين مفتوحة واسع'],
  ['jawOpen', 'الفك مفتوح'],
  ['mouthPressLeft', 'شفايف مضغوطة شمال'],
  ['mouthPressRight', 'شفايف مضغوطة يمين'],
  ['mouthSmileLeft', 'ابتسامة شمال'],
  ['mouthSmileRight', 'ابتسامة يمين'],
  ['noseSneerLeft', 'تجعيد أنف شمال'],
  ['noseSneerRight', 'تجعيد أنف يمين'],
  ['cheekPuff', 'خدود منفوخة'],
];
