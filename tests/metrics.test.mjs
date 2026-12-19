// TensionScope — صاحب الفكرة: مدحت زهران (Medhat Zahran) — جميع الحقوق محفوظة © 2026
// TensionScope measurement-logic tests. Run: node tests/metrics.test.mjs
import {
  estimatePitch,
  PauseTracker,
  variability,
  tensionIndex,
  frameMotion,
  faceTensionFromBlendshapes,
} from '../js/metrics.js';

let passed = 0;
let failed = 0;
function check(name, condition, detail = '') {
  if (condition) { passed++; console.log(`PASS ${name} ${detail}`); }
  else { failed++; console.log(`FAIL ${name} ${detail}`); }
}

function sine(freq, sampleRate = 48000, seconds = 0.1, amp = 0.5) {
  const n = Math.floor(sampleRate * seconds);
  const buf = new Float32Array(n);
  for (let i = 0; i < n; i++) buf[i] = amp * Math.sin((2 * Math.PI * freq * i) / sampleRate);
  return buf;
}

// Pitch on known-frequency waves (voice band).
for (const f of [100, 150, 220, 320]) {
  const est = estimatePitch(sine(f), 48000);
  check(`pitch ${f}Hz`, Math.abs(est - f) / f < 0.03, `-> ${est.toFixed(1)}Hz`);
}
// Harmonic-rich voice-like tone (fundamental + harmonics).
{
  const sr = 48000, f = 130, buf = new Float32Array(4800);
  for (let i = 0; i < buf.length; i++) {
    buf[i] = 0.4 * Math.sin((2 * Math.PI * f * i) / sr)
      + 0.2 * Math.sin((2 * Math.PI * 2 * f * i) / sr)
      + 0.1 * Math.sin((2 * Math.PI * 3 * f * i) / sr);
  }
  const est = estimatePitch(buf, sr);
  check('pitch harmonic 130Hz', Math.abs(est - f) / f < 0.04, `-> ${est.toFixed(1)}Hz`);
}
// Silence -> no pitch.
check('pitch silence', estimatePitch(new Float32Array(4800), 48000) === 0);

// Pause detection: speech, 1s silence, speech, 0.2s silence (too short), speech.
{
  const tr = new PauseTracker({ threshold: 0.02, minPauseMs: 350 });
  const feed = (level, from, to) => { for (let t = from; t <= to; t += 50) tr.update(level, t); };
  feed(0.2, 0, 1000);       // speech
  feed(0.001, 1050, 2050);  // 1s pause
  feed(0.2, 2100, 3000);    // speech
  feed(0.001, 3050, 3250);  // 0.2s gap — should NOT count
  feed(0.2, 3300, 4000);    // speech
  check('pause count', tr.pauseCount === 1, `-> ${tr.pauseCount}`);
  check('pause total ~1s', Math.abs(tr.totalPauseMsWithCurrent - 1000) <= 150,
    `-> ${tr.totalPauseMsWithCurrent}ms`);
}

// Variability + tension index bounds.
check('variability flat', variability([150, 150, 150, 150]) === 0);
check('variability moving', variability([100, 150, 200, 120]) > 0.2);
check('tension calm low', tensionIndex({}) === 0);
check('tension max bounded', tensionIndex({
  pitchVariability: 1, pauseRatio: 1, motion: 1, levelVariability: 2,
}) === 100);

// Frame motion.
check('frameMotion identical', frameMotion(new Float32Array([10, 20]), new Float32Array([10, 20])) === 0);
check('frameMotion changed', frameMotion(new Float32Array([0, 0]), new Float32Array([255, 255])) === 1);

// Face-tension formula from blendshapes (declared weights).
check('faceTension neutral', faceTensionFromBlendshapes({}) === 0);
check('faceTension brows down', faceTensionFromBlendshapes({
  browDownLeft: 1, browDownRight: 1,
}) === 30);
check('faceTension all max', faceTensionFromBlendshapes({
  browDownLeft: 1, browDownRight: 1, browInnerUp: 1,
  mouthPressLeft: 1, mouthPressRight: 1,
  noseSneerLeft: 1, noseSneerRight: 1, jawOpen: 1,
  eyeBlinkLeft: 1, eyeBlinkRight: 1,
}) === 100);

console.log(`\n${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
