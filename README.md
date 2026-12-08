---
title: English Voice & Music Studio
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
---

# English Voice & Music Studio

A cloud-ready Gradio app for:
- English voice cloning from an audio sample, only when you own the voice or have explicit permission.
- Long-form speech generation from up to 50,000 characters, split into manageable chunks and joined into one WAV file.
- Prompt-based original instrumental music generation using MusicGen.

## Important limitations
- Voice cloning must only be used with your own voice or a speaker's explicit, informed permission. Do not impersonate people or use generated audio deceptively.
- Music generation is prompt-based. This project does **not** copy, reproduce, or clone a copyrighted song or imitate a named living artist. Use prompts describing broad musical attributes instead.
- 50,000 characters is an input ceiling, not a guarantee of a 55-minute output. Actual duration depends on text length, speaking rate, pauses, model behavior, and available GPU memory.
- Long generation can take a substantial amount of time. A GPU-backed Hugging Face Space is strongly recommended.

## Run locally

Python 3.10 is recommended.

```bash
pip install -r requirements.txt
python app.py
```

Set `COQUI_TOS_AGREED=1` before launching if you accept the Coqui model terms:
```bash
# Linux/macOS
export COQUI_TOS_AGREED=1
python app.py
```

## Cloud deployment

1. Create a Hugging Face Space using the Gradio SDK.
2. Choose a GPU hardware tier (T4 or better recommended; larger GPU helps with long jobs).
3. Upload these files or connect this repository.
4. Add Space secret `COQUI_TOS_AGREED=1`.
5. Launch the Space and wait for the models to download on first startup.

Model downloads are large and first launch may take several minutes. Keep generated audio private and delete files you no longer need.

## Models
- Voice: Coqui XTTS-v2 (English supported; model license/terms apply).
- Music: MusicGen-small via Hugging Face Transformers (prompt-to-music, instrumental output).

## Current scope
English-only UI and speech workflow. This is an initial working scaffold; production deployment should add authentication, per-user quotas, durable job storage, rate limits, and a privacy-aware file retention policy.
