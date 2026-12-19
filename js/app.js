// TensionScope — صاحب الفكرة: مدحت زهران (Medhat Zahran) — جميع الحقوق محفوظة © 2026
// TensionScope — honest Arabic tension-signal demo.
// Real ML models, running locally in the browser:
//  1) MediaPipe Face Landmarker (@mediapipe/tasks-vision): 478 3D landmarks
//     + 52 blendshape scores in real time.
//  2) wav2vec2 speech-emotion (Transformers.js, Web Worker): 6-class
//     probability distribution over the recorded session audio.
// DSP measurements (pitch / pauses / level) are auxiliary signals and are
// labelled as measurements, not as a model. Demo mode uses generated data
// and is labelled as such; it never pretends to be a model.
// Verdict is always: inconclusive — tension is not lying.

import {
  rmsLevel,
  estimatePitch,
  PauseTracker,
  variability,
  tensionIndex,
  frameMotion,
  faceTensionFromBlendshapes,
  KEY_BLENDSHAPES,
} from './metrics.js';

// Open-ended session: runs until the user presses stop. No fixed duration.
const $ = (id) => document.getElementById(id);

const els = {
  stage: $('stage'),
  video: $('camVideo'),
  overlay: $('overlayCanvas'),
  placeholder: $('stagePlaceholder'),
  tag: $('stageTag'),
  countdown: $('countdown'),
  countdownNum: $('countdownNum'),
  wave: $('waveCanvas'),
  status: $('statusLine'),
  btnCamera: $('btnCamera'),
  btnZoom: $('btnZoom'),
  btnLive: $('btnLive'),
  btnDemo: $('btnDemo'),
  btnStop: $('btnStop'),
  btnAgain: $('btnAgain'),
  result: $('result'),
  resultSummary: $('resultSummary'),
  blendGrid: $('blendGrid'),
  blendEmpty: $('blendEmpty'),
  btnVoiceModel: $('btnVoiceModel'),
  emotionStatus: $('emotionStatus'),
  emotionBars: $('emotionBars'),
  mPitch: $('mPitch'), barPitch: $('barPitch'),
  mPitchVar: $('mPitchVar'), barPitchVar: $('barPitchVar'),
  mPauses: $('mPauses'), barPauses: $('barPauses'), mPausesHint: $('mPausesHint'),
  mMotion: $('mMotion'), barMotion: $('barMotion'),
  mMotionTitle: $('mMotionTitle'), mMotionHint: $('mMotionHint'),
  mTension: $('mTension'), barTension: $('barTension'),
};

const EMOTION_AR = {
  ANGRY: 'غضب', DISGUST: 'اشمئزاز', FEAR: 'خوف',
  HAPPY: 'سعادة', NEUTRAL: 'محايد', SAD: 'حزن',
};

// ---------- state ----------
let mode = null; // 'live' | 'demo'
let running = false;
let rafId = null;
let sessionStart = 0;
let stream = null;
let audioCtx = null;
let analyser = null;
let recorderNode = null;
let recordedChunks = [];
let recordedRate = 48000;
let lastRecording16k = null;
let faceLandmarker = null;
let faceModelState = 'idle'; // idle | loading | ready | failed
let lastVideoTime = -1;
let prevGray = null;
let demoPhase = 0;
let facing = 'user'; // 'user' = mirror mode | 'environment' = screen-analysis mode
let audioSource = null;
let zoomLevel = 1;
const screenMode = () => facing === 'environment';

const pauseTracker = new PauseTracker();
let pitchSamples = [];
let levelSamples = [];
let motionSamples = [];
let faceTensionSamples = [];
let latestBlend = null;
let latestMotion = 0;
let latestPitch = 0;
let timedPitch = [];      // {t: seconds, v: Hz} for coaching notes
let timedFaceTension = []; // {t: seconds, v: 0..100}

function setRichText(el, text) {
  el.textContent = '';
  const parts = String(text).split(/(<strong>.*?<\/strong>)/g);
  for (const part of parts) {
    if (!part) continue;
    const m = part.match(/^<strong>(.*)<\/strong>$/);
    if (m) {
      const strong = document.createElement('strong');
      strong.textContent = m[1];
      el.appendChild(strong);
    } else {
      el.appendChild(document.createTextNode(part));
    }
  }
}
function setStatus(html) { setRichText(els.status, html); }
function setBar(el, pct) { el.style.width = `${Math.min(100, Math.max(0, pct))}%`; }

function resetMeters() {
  pitchSamples = []; levelSamples = []; motionSamples = [];
  faceTensionSamples = []; latestBlend = null; latestMotion = 0; latestPitch = 0;
  timedPitch = []; timedFaceTension = [];
  pauseTracker.reset();
  els.mPitch.textContent = '—'; els.mPitchVar.textContent = '—';
  els.mPauses.textContent = '—'; els.mMotion.textContent = '—';
  els.mTension.textContent = '—';
  [els.barPitch, els.barPitchVar, els.barPauses, els.barMotion, els.barTension]
    .forEach((b) => setBar(b, 0));
  els.countdownNum.textContent = '00:00';
}

// ---------- blendshape panel ----------
const blendRows = new Map();
function buildBlendRows() {
  els.blendGrid.textContent = '';
  for (const [name, ar] of KEY_BLENDSHAPES) {
    const row = document.createElement('div');
    row.className = 'blend-row';
    const top = document.createElement('div'); top.className = 'blend-top';
    const nameSpan = document.createElement('span'); nameSpan.className = 'blend-name';
    nameSpan.textContent = ar + ' ';
    const enSpan = document.createElement('span'); enSpan.className = 'blend-en';
    enSpan.textContent = name;
    nameSpan.appendChild(enSpan);
    const valSpan = document.createElement('span'); valSpan.className = 'blend-val';
    valSpan.textContent = '—';
    top.append(nameSpan, valSpan);
    const bar = document.createElement('div'); bar.className = 'blend-bar';
    const fill = document.createElement('div'); fill.className = 'blend-fill';
    bar.appendChild(fill);
    row.append(top, bar);
    els.blendGrid.appendChild(row);
    blendRows.set(name, {
      val: row.querySelector('.blend-val'),
      fill: row.querySelector('.blend-fill'),
    });
  }
}
function renderBlendshapes(scores) {
  if (blendRows.size === 0) buildBlendRows();
  for (const [name] of KEY_BLENDSHAPES) {
    const row = blendRows.get(name);
    const v = scores && Number.isFinite(scores[name]) ? scores[name] : 0;
    row.val.textContent = v.toFixed(2);
    row.fill.style.width = `${Math.round(v * 100)}%`;
  }
}
function blendPanelMessage(text) {
  blendRows.clear();
  els.blendGrid.textContent = '';
  const p = document.createElement('p');
  p.className = 'blend-empty';
  p.textContent = text;
  els.blendGrid.appendChild(p);
}

// ---------- canvas helpers ----------
function fitCanvas(canvas) {
  const r = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.max(2, Math.round(r.width * dpr));
  canvas.height = Math.max(2, Math.round(r.height * dpr));
  return { w: canvas.width, h: canvas.height };
}

function drawWave(samples, demo = false) {
  const { w, h } = fitCanvas(els.wave);
  const ctx = els.wave.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(167,178,216,0.35)';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  ctx.strokeStyle = demo ? '#fbbf24' : '#22d3ee';
  ctx.lineWidth = Math.max(2, h / 40);
  ctx.beginPath();
  const n = samples.length;
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * w;
    const y = h / 2 + samples[i] * h * 0.46;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function drawLandmarks(landmarks) {
  const { w, h } = fitCanvas(els.overlay);
  const ctx = els.overlay.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (!landmarks || landmarks.length === 0) return;
  ctx.fillStyle = 'rgba(34,211,238,0.9)';
  const r = Math.max(1.4, w / 420);
  for (const p of landmarks) {
    // Video is mirrored with CSS; flip x so points sit on the face.
    const x = (screenMode() ? p.x : 1 - p.x) * w;
    const y = p.y * h;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
  }
}

function drawDemoFace(t) {
  const { w, h } = fitCanvas(els.overlay);
  const ctx = els.overlay.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2;
  const rx = Math.min(w, h) * 0.30, ry = Math.min(w, h) * 0.40;
  ctx.fillStyle = 'rgba(251,191,36,0.85)';
  // Synthetic point cloud — generated demo data, NOT a model output.
  for (let ring = 0; ring < 9; ring++) {
    const rr = 0.18 + ring * 0.10;
    const count = 10 + ring * 6;
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2 + ring * 0.35;
      const wobble = 1 + 0.03 * Math.sin(t / 300 + ring + i);
      const x = cx + Math.cos(a) * rx * rr * wobble;
      const y = cy + Math.sin(a) * ry * rr * wobble;
      ctx.beginPath(); ctx.arc(x, y, Math.max(1.4, w / 420), 0, Math.PI * 2); ctx.fill();
    }
  }
}

// ---------- face model ----------
async function loadFaceModel() {
  if (faceLandmarker) return faceLandmarker;
  if (faceModelState === 'loading') return null;
  faceModelState = 'loading';
  try {
    const vision = await import(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.20/vision_bundle.mjs'
    );
    const fileset = await vision.FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.20/wasm'
    );
    const options = (delegate) => ({
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        delegate,
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: false,
    });
    try {
      faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('GPU'));
    } catch {
      faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('CPU'));
    }
    faceModelState = 'ready';
    return faceLandmarker;
  } catch (err) {
    faceModelState = 'failed';
    console.warn('Face Landmarker failed to load:', err);
    return null;
  }
}

const grayCanvas = document.createElement('canvas');
grayCanvas.width = 64; grayCanvas.height = 48;
function frameMotionFallback() {
  const ctx = grayCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(els.video, 0, 0, 64, 48);
  const data = ctx.getImageData(0, 0, 64, 48).data;
  const gray = new Float32Array(64 * 48);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  }
  const motion = prevGray ? frameMotion(prevGray, gray) : 0;
  prevGray = gray;
  return motion;
}

// ---------- emotion model worker ----------
let emotionWorker = null;
let emotionReady = false;
let emotionLoading = false;

function ensureEmotionWorker() {
  if (emotionWorker) return emotionWorker;
  emotionWorker = new Worker(new URL('./emotion-worker.js', import.meta.url), { type: 'module' });
  emotionWorker.onmessage = (event) => {
    const msg = event.data || {};
    if (msg.type === 'progress') {
      const mb = (n) => (n / 1048576).toFixed(0);
      setRichText(els.emotionStatus,
        `بينزّل الموديل… <strong>${Math.round(msg.progress || 0)}٪</strong>` +
        (msg.total ? ` (${mb(msg.loaded)} من ${mb(msg.total)} ميجا)` : ''));
    } else if (msg.type === 'ready') {
      emotionReady = true;
      emotionLoading = false;
      els.btnVoiceModel.disabled = true;
      els.btnVoiceModel.textContent = 'موديل الصوت مفعّل';
      setRichText(els.emotionStatus,
        '<strong>الموديل جاهز.</strong> اعمل جلسة قياس بالكاميرا والمايك، وبعدها هنعرض توزيع المشاعر من صوتك.');
      if (lastRecording16k && lastRecording16k.length > 16000) classifyRecording();
    } else if (msg.type === 'result') {
      renderEmotion(msg.results, msg.windows);
    } else if (msg.type === 'error') {
      emotionLoading = false;
      els.btnVoiceModel.disabled = false;
      els.emotionStatus.textContent =
        `حصلت مشكلة في تحميل أو تشغيل موديل الصوت: ${msg.message} — جرّب تاني وانت متصل بالإنترنت.`;
    }
  };
  emotionWorker.onerror = (err) => {
    emotionLoading = false;
    els.btnVoiceModel.disabled = false;
    els.emotionStatus.textContent = `مشكلة في عامل موديل الصوت: ${err.message || 'خطأ غير معروف'}`;
  };
  return emotionWorker;
}

function renderEmotion(results, windows) {
  els.emotionBars.hidden = false;
  els.emotionBars.textContent = '';
  for (const r of results) {
    const pct = Math.round(r.score * 100);
    const row = document.createElement('div');
    row.className = 'emotion-row';
    const top = document.createElement('div'); top.className = 'blend-top';
    const nameSpan = document.createElement('span');
    nameSpan.textContent = (EMOTION_AR[r.label] || r.label) + ' ';
    const enSpan = document.createElement('span'); enSpan.className = 'blend-en';
    enSpan.textContent = r.label;
    nameSpan.appendChild(enSpan);
    const valSpan = document.createElement('span'); valSpan.className = 'blend-val';
    valSpan.textContent = pct + '٪';
    top.append(nameSpan, valSpan);
    const bar = document.createElement('div'); bar.className = 'blend-bar';
    const fill = document.createElement('div');
    fill.className = 'blend-fill emotion-fill';
    fill.style.width = pct + '%';
    bar.appendChild(fill);
    row.append(top, bar);
    els.emotionBars.appendChild(row);
  }
  setRichText(els.emotionStatus,
    '<strong>دي مخرجات الموديل الفعلية على صوت جلستك.</strong> توزيع احتمالات، مش حكم على مشاعرك — وافتكر إنه متدرب غالبًا على كلام تمثيلي إنجليزي.' +
    (windows && windows > 1 ? ` التحليل اتعمل على ${windows} نوافذ صوتية موزعة على التسجيل واتاخد متوسطها.` : ''));
}

function classifyRecording() {
  if (!emotionReady || !lastRecording16k) return;
  els.emotionStatus.textContent = 'الموديل بيحلّل صوت الجلسة دلوقتي…';
  // Copy so the buffer can be transferred without losing our reference.
  const copy = new Float32Array(lastRecording16k);
  ensureEmotionWorker().postMessage({ type: 'classify', audio: copy }, [copy.buffer]);
}

els.btnVoiceModel.addEventListener('click', () => {
  if (emotionReady || emotionLoading) return;
  emotionLoading = true;
  els.btnVoiceModel.disabled = true;
  els.emotionStatus.textContent = 'بدأ تنزيل موديل الصوت (حوالي 95MB، مرة واحدة وبيتخزّن في متصفحك)…';
  ensureEmotionWorker().postMessage({ type: 'load' });
});

// ---------- session flow ----------
function updateMeters(elapsedMs) {
  const pitches = pitchSamples.filter((p) => p > 0);
  const meanPitch = pitches.length
    ? pitches.reduce((a, b) => a + b, 0) / pitches.length : 0;
  const pitchVar = variability(pitches);
  const pauseRatio = elapsedMs > 0
    ? pauseTracker.totalPauseMsWithCurrent / elapsedMs : 0;
  const motionAvg = motionSamples.length
    ? motionSamples.reduce((a, b) => a + b, 0) / motionSamples.length : 0;
  const faceTension = faceTensionSamples.length
    ? faceTensionSamples.reduce((a, b) => a + b, 0) / faceTensionSamples.length : 0;

  els.mPitch.textContent = meanPitch ? String(Math.round(meanPitch)) : '—';
  setBar(els.barPitch, meanPitch ? ((meanPitch - 70) / 330) * 100 : 0);
  els.mPitchVar.textContent = pitches.length > 2 ? String(Math.round(pitchVar * 100)) : '—';
  setBar(els.barPitchVar, pitchVar * 220);
  els.mPauses.textContent = String(pauseTracker.pauseCount);
  setBar(els.barPauses, pauseRatio * 160);
  els.mPausesHint.textContent =
    `مجموع السكوت ${(pauseTracker.totalPauseMsWithCurrent / 1000).toFixed(1)} ثانية من الجلسة`;

  if (mode === 'live' && faceModelState === 'ready') {
    els.mMotionTitle.textContent = 'توتر الوجه (من درجات الموديل)';
    els.mMotionHint.textContent = 'مشتق بشفافية من blendshapes الموديل — المعادلة في README';
    els.mMotion.textContent = String(Math.round(faceTension));
    setBar(els.barMotion, faceTension);
  } else if (mode === 'live') {
    els.mMotionTitle.textContent = 'حركة الإطار (بدون تتبع وجه)';
    els.mMotionHint.textContent = 'موديل الوجه مش متاح، فبنقيس حركة الصورة بس — قياس أضعف وموسوم كده';
    els.mMotion.textContent = (motionAvg * 100).toFixed(1);
    setBar(els.barMotion, motionAvg * 400);
  } else {
    els.mMotionTitle.textContent = 'حركة الوجه (بيانات تجريبية)';
    els.mMotionHint.textContent = 'أرقام مولّدة للعرض بس — مفيش موديل شغال في الوضع التجريبي';
    els.mMotion.textContent = String(Math.round(faceTension));
    setBar(els.barMotion, faceTension);
  }

  const tension = tensionIndex({
    pitchVariability: pitchVar,
    pauseRatio,
    motion: mode === 'live' && faceModelState !== 'ready' ? motionAvg : faceTension / 400,
    levelVariability: variability(levelSamples),
  });
  els.mTension.textContent = String(tension);
  setBar(els.barTension, tension);
  return { meanPitch, pitchVar, pauseRatio, faceTension, tension };
}

function finishSession(completed) {
  running = false;
  cancelAnimationFrame(rafId);
  els.btnStop.hidden = true;
  els.btnLive.disabled = false;
  els.btnDemo.disabled = false;
  els.countdown.hidden = true;

  // Keep the recording (16 kHz mono) for the emotion model.
  if (mode === 'live' && recordedChunks.length) {
    const total = recordedChunks.reduce((a, c) => a + c.length, 0);
    const merged = new Float32Array(total);
    let offset = 0;
    for (const c of recordedChunks) { merged.set(c, offset); offset += c.length; }
    const ratio = recordedRate / 16000;
    const outLen = Math.floor(merged.length / ratio);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) out[i] = merged[Math.floor(i * ratio)];
    lastRecording16k = out;
  }
  stopStream();

  if (!completed) {
    setStatus('الجلسة وقفت قبل ما تكمّل. تقدر تبدأ من جديد في أي وقت.');
    els.tag.hidden = true;
    return;
  }

  const elapsedMs = performance.now() - sessionStart;
  const s = updateMeters(elapsedMs);
  const demoNote = mode === 'demo' ? ' ودي كانت بيانات تجريبية مولّدة، مش قياس حقيقي.' : '';
  const peak = (arr) => arr.length
    ? arr.reduce((a, b) => (b.v > a.v ? b : a)) : null;
  const peakPitch = peak(timedPitch);
  const peakFace = peak(timedFaceTension);
  const coaching = [];
  if (peakPitch && s.meanPitch) {
    coaching.push(`صوتك عليّ لأعلى حدة حوالين الثانية ${Math.max(1, Math.round(peakPitch.t))} (${Math.round(peakPitch.v)} هرتز، ومتوسطك ${Math.round(s.meanPitch)})`);
  }
  coaching.push(pauseTracker.pauseCount
    ? `وقفت ${pauseTracker.pauseCount} مرة بمجموع ${(pauseTracker.totalPauseMsWithCurrent / 1000).toFixed(1)} ثانية سكوت`
    : 'كلامك كان متواصل من غير وقفات طويلة');
  if (peakFace) {
    coaching.push(`وشك كان أشد ما يكون حوالين الثانية ${Math.max(1, Math.round(peakFace.t))}`);
  }
  const durSec = Math.round(elapsedMs / 1000);
  const who = screenMode() && mode === 'live' ? 'ملاحظات أسلوب التقديم اللي حلّلته' : 'ملاحظات تمرينك';
  els.resultSummary.textContent =
    `${who} (جلسة ${durSec} ثانية): ${coaching.join('، ')}. ` +
    `تغيّر نبرتك ${Math.round(s.pitchVar * 100)}٪ ومؤشر التوتر التقريبي ${s.tension} من 100.${demoNote} ` +
    (screenMode() && mode === 'live'
      ? 'دي ملاحظات على أسلوب تقديم وتوتر ووقفات عشان تتعلم، ومفيش فيها أي حكم على صدق المذيع أو كذبه.'
      : 'دي ملاحظات على أدائك انت عشان تدرّب نفسك، ومفيش فيها أي حكم على صدق أو كذب.');
  els.result.hidden = false;
  els.result.scrollIntoView({ behavior: 'smooth', block: 'start' });
  setStatus('<strong>خلصت الجلسة.</strong> النتيجة تحت — وهي دايمًا: غير حاسم.');

  if (mode === 'live') {
    if (emotionReady) classifyRecording();
    else if (!emotionLoading) {
      els.emotionStatus.textContent =
        'تسجيل جلستك جاهز عندك على جهازك. فعّل موديل الصوت فوق (تنزيل حوالي 95MB مرة واحدة) وهنحلّل التسجيل ده فورًا.';
    }
  }
}

function stopStream() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  if (recorderNode) { try { recorderNode.disconnect(); } catch { /* noop */ } recorderNode = null; }
  if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
  analyser = null;
  audioSource = null;
  els.video.srcObject = null;
  els.video.hidden = true;
}

function tick(now) {
  if (!running) return;
  const elapsed = now - sessionStart;
  const totalSec = Math.floor(elapsed / 1000);
  els.countdownNum.textContent =
    `${String(Math.floor(totalSec / 60)).padStart(2, '0')}:${String(totalSec % 60).padStart(2, '0')}`;

  if (mode === 'demo') {
    demoPhase += 1;
    const t = elapsed / 1000;
    // Generated demo signal: voice-like bursts with pauses. Labelled demo.
    const speaking = Math.sin(t * 0.9) > -0.72;
    const basePitch = 150 + 45 * Math.sin(t * 1.7) + 18 * Math.sin(t * 4.3);
    const level = speaking ? 0.16 + 0.10 * Math.abs(Math.sin(t * 6)) : 0.004;
    const wave = new Float32Array(512);
    for (let i = 0; i < wave.length; i++) {
      wave[i] = speaking
        ? Math.sin((i / 512) * Math.PI * 2 * (basePitch / 28)) * level * 2.4
        : (Math.random() - 0.5) * 0.01;
    }
    drawWave(wave, true);
    drawDemoFace(elapsed);
    if (speaking) { pitchSamples.push(basePitch); timedPitch.push({ t, v: basePitch }); }
    levelSamples.push(level);
    pauseTracker.update(level, elapsed);
    const demoFaceTension = 34 + 22 * Math.sin(t * 1.3) + 8 * Math.sin(t * 3.7);
    faceTensionSamples.push(Math.max(0, demoFaceTension));
    timedFaceTension.push({ t, v: Math.max(0, demoFaceTension) });
    motionSamples.push(0.05);
  } else if (mode === 'live') {
    // Audio DSP measurements.
    if (analyser) {
      const buf = new Float32Array(analyser.fftSize);
      analyser.getFloatTimeDomainData(buf);
      const level = rmsLevel(buf);
      levelSamples.push(level);
      pauseTracker.update(level, elapsed);
      const pitch = estimatePitch(buf, audioCtx.sampleRate);
      latestPitch = pitch;
      if (pitch > 0) { pitchSamples.push(pitch); timedPitch.push({ t: elapsed / 1000, v: pitch }); }
      drawWave(buf.subarray(0, 1024));
    }
    // Face model inference.
    if (faceLandmarker && els.video.readyState >= 2 && els.video.currentTime !== lastVideoTime) {
      lastVideoTime = els.video.currentTime;
      try {
        const res = faceLandmarker.detectForVideo(els.video, performance.now());
        const landmarks = res.faceLandmarks && res.faceLandmarks[0];
        drawLandmarks(landmarks || []);
        const cats = res.faceBlendshapes && res.faceBlendshapes[0] && res.faceBlendshapes[0].categories;
        if (cats) {
          const scores = {};
          for (const c of cats) scores[c.categoryName] = c.score;
          latestBlend = scores;
          renderBlendshapes(scores);
          const ft = faceTensionFromBlendshapes(scores);
          faceTensionSamples.push(ft);
          timedFaceTension.push({ t: elapsed / 1000, v: ft });
        }
        if (!landmarks) {
          setStatus('<strong>الموديل مش شايف وش</strong> — قرّب من الكاميرا وخلي النور على وشك.');
        }
      } catch (err) {
        console.warn('Face inference error:', err);
      }
    } else if (!faceLandmarker && els.video.readyState >= 2) {
      latestMotion = frameMotionFallback();
      motionSamples.push(latestMotion);
      drawLandmarks([]);
    }
  }

  updateMeters(elapsed);
  rafId = requestAnimationFrame(tick);
}

function beginSession(nextMode) {
  mode = nextMode;
  running = true;
  resetMeters();
  els.result.hidden = true;
  els.placeholder.hidden = true;
  els.btnLive.disabled = true;
  els.btnDemo.disabled = true;
  els.btnStop.hidden = false;
  els.countdown.hidden = false;
  els.tag.hidden = false;
  sessionStart = performance.now();
  rafId = requestAnimationFrame(tick);
}

async function startLive() {
  setStatus('بنطلب إذن الكاميرا والمايك…');
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch {
    setStatus('ما قدرناش نوصل للكاميرا أو المايك. اسمح بالإذن من المتصفح، أو جرّب <strong>الوضع التجريبي</strong> من غير أي إذن.');
    return;
  }
  els.video.srcObject = stream;
  els.video.hidden = false;
  els.video.classList.toggle('no-mirror', screenMode());
  await els.video.play().catch(() => {});

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  recordedRate = audioCtx.sampleRate;
  recordedChunks = [];
  attachAudio(stream);

  els.tag.textContent = screenMode()
    ? 'وضع تحليل الشاشة — أسلوب تقديم، مش حكم على صدق'
    : 'قياس حقيقي — موديل وجه + قياس صوتي';
  els.tag.classList.remove('demo');
  blendPanelMessage('موديل الوجه بيتحمّل… (حوالي 4 ميجا، مرة واحدة)');
  setStatus(screenMode()
    ? '<strong>وضع تحليل الشاشة بدأ.</strong> وجّه الكاميرا الخلفية لوش المذيع وقرّب الموبايل من الشاشة على قد ما تقدر، واضغط إيقاف لما تخلص. بنحلّل أسلوب التقديم والتوتر والوقفات للتعلم، مش صدق المذيع.'
    : '<strong>الجلسة بدأت.</strong> اتكلم عادي وبص للكاميرا، واضغط إيقاف لما تخلص. موديل الوجه بيتحمّل في الخلفية.');
  beginSession('live');

  loadFaceModel().then((model) => {
    if (mode !== 'live') return;
    if (model) {
      setStatus('<strong>موديل الوجه اشتغل.</strong> النقط والدرجات اللي شايفها مخرجاته الفعلية لحظيًا.');
      buildBlendRows();
    } else {
      blendPanelMessage('موديل الوجه ما قدرش يتحمّل (شبكة أو جهاز). شغالين بوضع احتياطي صادق: قياس حركة الإطار بس، من غير تتبع وجه.');
      setStatus('<strong>وضع احتياطي:</strong> موديل الوجه مش متاح، بنقيس حركة الإطار وقياسات الصوت بس.');
    }
  });
}

function startDemo() {
  els.video.hidden = true;
  els.tag.textContent = 'بيانات تجريبية — مش موديل';
  els.tag.classList.add('demo');
  blendPanelMessage('الوضع التجريبي: مفيش موديل وجه شغال هنا، والأرقام مولّدة عشان تشوف الشكل بس. شغّل الكاميرا عشان تشوف درجات الموديل الحقيقية.');
  setStatus('<strong>وضع تجريبي.</strong> كل اللي شايفه بيانات مولّدة وموسومة كده — مش قياس ومش موديل.');
  beginSession('demo');
}

els.btnLive.addEventListener('click', startLive);
els.btnDemo.addEventListener('click', startDemo);
els.btnStop.addEventListener('click', () => finishSession(true));
els.btnAgain.addEventListener('click', () => {
  els.result.hidden = true;
  window.scrollTo({ top: 0, behavior: 'smooth' });
  setStatus('جاهز لجلسة جديدة. اختار طريقة البدء.');
});

// ---------- camera switching (mirror / screen-analysis) ----------
function attachAudio(mediaStream) {
  if (audioSource) { try { audioSource.disconnect(); } catch { /* noop */ } }
  audioSource = audioCtx.createMediaStreamSource(mediaStream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 2048;
  audioSource.connect(analyser);
  // Capture raw samples locally for the emotion model (never uploaded).
  if (!recorderNode) {
    recorderNode = audioCtx.createScriptProcessor(4096, 1, 1);
    recorderNode.onaudioprocess = (e) => {
      if (running && mode === 'live') {
        recordedChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      }
    };
    recorderNode.connect(audioCtx.destination);
  }
  audioSource.connect(recorderNode);
}

function updateCameraButton() {
  els.btnCamera.textContent = screenMode()
    ? 'الكاميرا الأمامية — وضع المراية'
    : 'الكاميرا الخلفية — وضع تحليل الشاشة';
  els.btnZoom.hidden = !screenMode();
}

async function switchCamera() {
  facing = screenMode() ? 'user' : 'environment';
  zoomLevel = 1;
  els.btnZoom.textContent = 'تقريب الكاميرا ×2';
  updateCameraButton();
  if (!running || mode !== 'live') {
    setStatus(screenMode()
      ? '<strong>وضع تحليل الشاشة.</strong> اضغط «ابدأ بالكاميرا والمايك» ووجّه الموبايل لوش المذيع على التليفزيون، وقرّبه من الشاشة. بنحلّل أسلوب التقديم والتوتر والوقفات للتعلم، مش صدق المذيع — النتيجة دايمًا غير حاسم.'
      : 'وضع المراية بالكاميرا الأمامية. اضغط «ابدأ بالكاميرا والمايك» واتكلم براحتك، ووقّف الجلسة بنفسك لما تخلص.');
    return;
  }
  // Swap the stream mid-session, keeping the session and recording alive.
  try {
    const next = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: { echoCancellation: true, noiseSuppression: true },
    });
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = next;
    els.video.srcObject = stream;
    els.video.classList.toggle('no-mirror', screenMode());
    await els.video.play().catch(() => {});
    attachAudio(stream);
    els.tag.textContent = screenMode()
      ? 'وضع تحليل الشاشة — أسلوب تقديم، مش حكم على صدق'
      : 'قياس حقيقي — موديل وجه + قياس صوتي';
    setStatus(screenMode()
      ? '<strong>اتبدلت للكاميرا الخلفية.</strong> وجّهها لوش المذيع وقرّب من الشاشة.'
      : '<strong>اتبدلت للكاميرا الأمامية.</strong> الجلسة مكملة زي ما هي.');
  } catch {
    setStatus('ما قدرناش نبدّل الكاميرا. الجلسة مكملة بالكاميرا الحالية.');
  }
}

async function cycleZoom() {
  const track = stream && stream.getVideoTracks()[0];
  const caps = track && track.getCapabilities ? track.getCapabilities() : null;
  if (!caps || !caps.zoom) {
    setStatus('المتصفح أو الكاميرا دي مش بيدعموا التقريب الرقمي هنا — قرّب الموبايل بنفسك من الشاشة وخلي وش المذيع مالي الكادر.');
    return;
  }
  const max = Math.min(3, caps.zoom.max || 1);
  zoomLevel = zoomLevel >= max ? 1 : Math.min(max, zoomLevel + 1);
  try {
    await track.applyConstraints({ advanced: [{ zoom: zoomLevel }] });
    els.btnZoom.textContent = zoomLevel >= max ? 'إلغاء التقريب' : `تقريب الكاميرا ×${zoomLevel + 1}`;
    setStatus(`التقريب دلوقتي ×${zoomLevel}.`);
  } catch {
    setStatus('التقريب ما اشتغلش على الجهاز ده — قرّب الموبايل بنفسك من الشاشة.');
  }
}

els.btnCamera.addEventListener('click', switchCamera);
els.btnZoom.addEventListener('click', cycleZoom);
updateCameraButton();

// Idle wave so the stage does not look dead.
drawWave(new Float32Array(512).map((_, i) => Math.sin(i / 22) * 0.05));
