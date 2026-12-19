// TensionScope — صاحب الفكرة: مدحت زهران (Medhat Zahran) — جميع الحقوق محفوظة © 2026
// TensionScope — speech-emotion model worker.
// Real model: onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX
// (wav2vec2 base fine-tuned for 6-class speech emotion, q8 quantized,
// ~95 MB, downloaded once from Hugging Face and cached by the browser).
// Inference runs locally in this worker; audio never leaves the device.
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.2/dist/transformers.min.js';

env.allowLocalModels = false;

const MODEL_ID = 'onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX';
let classifier = null;
let loading = null;

async function load() {
  if (classifier) return classifier;
  if (!loading) {
    loading = pipeline('audio-classification', MODEL_ID, {
      dtype: 'q8',
      progress_callback: (p) => {
        if (p && p.status === 'progress' && p.file && p.file.endsWith('.onnx')) {
          self.postMessage({
            type: 'progress',
            loaded: p.loaded || 0,
            total: p.total || 0,
            progress: p.progress || 0,
          });
        }
      },
    }).then((c) => {
      classifier = c;
      return c;
    });
  }
  return loading;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    if (msg.type === 'load') {
      await load();
      self.postMessage({ type: 'ready' });
    } else if (msg.type === 'classify') {
      const c = await load();
      // msg.audio: Float32Array, 16 kHz mono, values in [-1, 1].
      // Long open-ended sessions are analysed in 10-second windows spread
      // evenly over the recording (at most 12 windows = bounded work on a
      // phone) and the probability distributions are averaged.
      const WINDOW = 16000 * 10;
      const MAX_WINDOWS = 12;
      const audio = msg.audio;
      const starts = [];
      if (audio.length <= WINDOW) {
        starts.push(0);
      } else {
        const count = Math.min(MAX_WINDOWS, Math.ceil(audio.length / WINDOW));
        for (let i = 0; i < count; i++) {
          starts.push(Math.floor((i * (audio.length - WINDOW)) / Math.max(1, count - 1)));
        }
      }
      const totals = new Map();
      for (const start of starts) {
        const slice = audio.subarray(start, Math.min(audio.length, start + WINDOW));
        const output = await c(slice, { top_k: 6 });
        for (const r of (Array.isArray(output) ? output : [output])) {
          totals.set(r.label, (totals.get(r.label) || 0) + r.score / starts.length);
        }
      }
      const results = [...totals.entries()]
        .map(([label, score]) => ({ label, score }))
        .sort((a, b) => b.score - a.score);
      self.postMessage({ type: 'result', results, windows: starts.length });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message ? err.message : err) });
  }
};
