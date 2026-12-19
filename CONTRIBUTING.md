# Contributing — TensionScope

Idea owner: Medhat Zahran (مدحت زهران).

TensionScope is an experimental Arabic self-training mirror. It is **not** a
lie detector, and contributions must keep that honest framing.

## Ways to help

1. **Record your voice** for the Egyptian voice-emotion dataset:
   https://medhatzahran7.github.io/tension-scope/record.html
   Recordings stay on your device until you choose to send the files.
   Only send recordings you made yourself and agree to share for model
   training and open publication of the resulting model.
2. **Code**: open an issue or a pull request. Keep everything local-first:
   no uploads, no tracking, no API keys, no invented accuracy claims.
3. **Evaluation**: test on real Egyptian speech and report honest numbers,
   speaker-independent (test speakers must never appear in training).

## Rules

- Never present demo or synthetic data as real model output.
- Never claim lie detection or judge other people with this tool.
- Run `node tests/metrics.test.mjs` before opening a pull request.
