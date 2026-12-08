# Local English Voice Cloner — Intel Iris Xe / CPU edition

A local Windows-first English voice cloning app for systems without an NVIDIA CUDA GPU, including Intel Iris Xe integrated graphics.

It uses OpenVoice V2 for tone-colour conversion, MeloTTS for base English speech, CPU-only PyTorch and a local Gradio interface at http://127.0.0.1:7860. It does not use a Hugging Face Space, Gradio Client, Hugging Face Inference API, or Hugging Face Hub model downloads. Model/checkpoint files are downloaded directly from MyShell S3 on first use and cached locally.

OpenVoice V1/V2 and MeloTTS publish MIT licences. Read and retain their upstream licence notices:
- https://github.com/myshell-ai/OpenVoice
- https://github.com/myshell-ai/MeloTTS

The OpenVoice converter adds its built-in @MyShell watermark to generated audio.

## Windows setup (recommended)

1. Install 64-bit Python 3.10. These dependencies are pinned for this Python version.
2. Download this GitHub repository to a normal folder on your Desktop, for example Desktop\Ai-voice-cloner.
3. Double-click INSTALL_CPU_WINDOWS.bat and let setup finish. It creates a private .venv and installs CPU-only PyTorch.
4. After installation, double-click RUN_VOICE_CLONER.bat.
5. Open http://127.0.0.1:7860 if the browser does not open automatically.

## Manual installation

Open CMD or PowerShell in the repository folder:

    py -3.10 -m venv .venv
    .\.venv\Scripts\activate
    python -m pip install --upgrade pip setuptools wheel

Install PyTorch CPU wheels (the official PyTorch 2.2.2 CPU-only command):

    python -m pip install torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu

Then install the app dependencies and the two source packages without their legacy, conflicting optional pins:

    pip install -r requirements.txt
    pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
    pip install --no-deps git+https://github.com/myshell-ai/MeloTTS.git
    python -m unidic download
    python app.py

## First launch

The first generation downloads OpenVoice V2 checkpoints from MyShell public S3 storage and the English MeloTTS checkpoint/config from MyShell's direct S3 mirror. These downloads are large; keep a stable internet connection and several GB of free disk space. The app caches files locally. Later requests reuse those files.

It sets HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1, loads MeloTTS with use_hf=False, and disables MeloTTS's optional BERT context feature. This avoids the bert-base-uncased Hub download; the trade-off can be a small reduction in pronunciation/prosody quality. It does not request voice generation from Hugging Face. Internet is still needed on first setup for Python packages, model files and the pronunciation dictionary.

## Intel Iris Xe / CPU limits

- Intel Iris Xe is an integrated graphics device, not an NVIDIA CUDA GPU. This build explicitly runs PyTorch on the CPU and does not use Iris Xe for neural-network inference.
- MeloTTS documents CPU real-time inference, but OpenVoice adds an additional conversion step; on some laptops a full voice clone will be slower than real time.
- 8 GB profile: two PyTorch CPU threads, one BLAS/NumExpr thread, 200-character chunks, inference mode and garbage collection after each output chunk.
- Text is processed sequentially and streamed into the final WAV. The 50,000-character input ceiling is not a guarantee every laptop can comfortably process the full request.
- Start with 300–500 characters and a 5–15 second clean reference recording. If Windows becomes low on memory, close browsers and other programs, then use smaller scripts.
- Keep Windows virtual memory/page file on System managed size. This can reduce out-of-memory failures, but disk paging is much slower than physical RAM.
- More system RAM helps because integrated graphics share system memory. Your RAM amount and processor model will affect speed.
- Generated WAV files are saved in generated_audio on your computer. This is a local app, not a public cloud service.

## Voice permissions

Only upload your own reference voice or recordings for which you have explicit, informed permission. Do not impersonate anyone or create deceptive audio.
