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
      const output = await c(msg.audio, { top_k: 6 });
      const results = (Array.isArray(output) ? output : [output])
        .map((r) => ({ label: r.label, score: r.score }))
        .sort((a, b) => b.score - a.score);
      self.postMessage({ type: 'result', results });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message ? err.message : err) });
  }
};
