# Local English Voice Cloner

A self-hosted English voice-cloning app. It does not use a Hugging Face Space, Gradio Client, Hugging Face Inference API, Transformers model download, or Hugging Face Hub model files.

## How it works

- Voice cloning: OpenVoice V2.
- Base English speech: MeloTTS.
- OpenVoice checkpoint files: downloaded from MyShell public S3 storage.
- MeloTTS English config/checkpoint: MeloTTS is initialized with use_hf=False, so it downloads from MyShell's direct S3 mirror.
- Interface: Gradio on your own computer or server.
- Text limit: up to 50,000 characters per request, generated in chunks and joined into one WAV file.
- Base accents: Default, US, British, Indian and Australian. The reference recording supplies the cloned tone colour.

OpenVoice V1/V2 and MeloTTS publish MIT licences. Read and retain their upstream licence notices:
- https://github.com/myshell-ai/OpenVoice
- https://github.com/myshell-ai/MeloTTS

The OpenVoice converter adds its built-in @MyShell watermark to the generated audio.

## Run on Windows

Use 64-bit Python 3.10. Open PowerShell in the repository folder.

1. Create and activate a virtual environment:

    py -3.10 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip

2. Install PyTorch and torchaudio 2.2.2.

For CPU-only use:

    pip install torch==2.2.2 torchaudio==2.2.2

For an NVIDIA GPU, use the matching official PyTorch CUDA wheel command for the 2.2.2 release from:
https://pytorch.org/get-started/previous-versions/

3. Install the remaining app dependencies:

    pip install -r requirements.txt

4. Start the app:

    python app.py

The browser opens at http://127.0.0.1:7860. Generated WAV files are saved in the generated_audio folder.

## Run on Linux

Use Python 3.10 and install system packages for audio support. On Ubuntu/Debian, install ffmpeg, libsndfile1, git and build-essential.

    python3.10 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip

Install PyTorch 2.2.2 and torchaudio 2.2.2 for the chosen CPU/CUDA setup, then run:

    pip install -r requirements.txt
    python app.py

## First launch

The first generation downloads the OpenVoice V2 checkpoint archive from MyShell public S3 storage and the English MeloTTS checkpoint/config from MyShell's direct S3 mirror. The download is large; keep a stable internet connection and several GB of free disk space. The app stores model files locally in checkpoints_v2 and the MeloTTS cache. Later generations reuse them.

The app sets HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1, and explicitly initializes MeloTTS with use_hf=False. It does not call a Hugging Face Space or model endpoint.

## Hardware and limits

- An NVIDIA GPU is recommended for long scripts. CPU mode is supported, but long requests can take much longer.
- 50,000 characters is an input ceiling, not a guarantee of 55 minutes. Duration depends on the script, punctuation, speed and model output.
- Long scripts can take a substantial amount of time and require RAM and disk space.
- This version runs locally. To make it available online without Hugging Face, deploy it to your own GPU VPS/cloud server and configure authentication, quotas and access controls. Do not expose an unauthenticated public server.

## Responsible use

Only upload your own reference voice or recordings for which you have explicit, informed permission. Do not impersonate anyone or create deceptive audio.
