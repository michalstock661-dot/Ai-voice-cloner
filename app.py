import os

# Prevent model code from trying Hugging Face Hub / Transformers downloads.
# MeloTTS below is explicitly initialized with use_hf=False (MyShell S3).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import gc
import re
import shutil
import tempfile
import threading
import traceback
import urllib.request
import uuid
import zipfile
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints_v2"
OUTPUTS = ROOT / "generated_audio"
CHECKPOINT_URL = "https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip"
MAX_CHARS = 50_000
CHUNK_SIZE = 200  # Conservative chunk size for an 8 GB Windows laptop.

lock = threading.Lock()
converter = None
melo = None
torch_module = None
device = None
source_embeddings = {}


def split_text(text, limit=CHUNK_SIZE):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        raise gr.Error("Please enter English text.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Maximum script length is {MAX_CHARS:,} characters.")
    chunks = []
    remaining = text
    marks = (". ", "? ", "! ", "; ", ": ", ", ")
    while len(remaining) > limit:
        cut = max(remaining.rfind(mark, 0, limit) for mark in marks)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        cut = limit if cut <= 0 else cut + 1
        part = remaining[:cut].strip()
        if part:
            chunks.append(part)
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def ensure_checkpoints(progress):
    if (CHECKPOINTS / "converter" / "config.json").is_file():
        return
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    archive_path = ROOT / "openvoice_v2_checkpoints.zip"
    progress(0.04, desc="Downloading OpenVoice V2 checkpoints from MyShell")
    try:
        request = urllib.request.Request(
            CHECKPOINT_URL, headers={"User-Agent": "LocalEnglishVoiceCloner/1.0"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            with open(archive_path, "wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    downloaded += len(block)
                    if total:
                        progress(0.04 + 0.22 * min(downloaded / total, 1.0),
                                 desc="Downloading OpenVoice checkpoints")
        progress(0.28, desc="Extracting model files")
        with zipfile.ZipFile(archive_path) as archive:
            names = [name.replace("\\", "/") for name in archive.namelist()]
            destination = ROOT if any(n.startswith("checkpoints_v2/") for n in names) else CHECKPOINTS
            base = destination.resolve()
            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                if target != base and base not in target.parents:
                    raise RuntimeError("Unsafe path inside checkpoint archive.")
            archive.extractall(destination)
    finally:
        if archive_path.exists():
            archive_path.unlink()
    if not (CHECKPOINTS / "converter" / "config.json").is_file():
        raise RuntimeError("The downloaded archive did not contain checkpoints_v2/converter/config.json.")


def load_models(progress):
    global converter, melo, torch_module, device
    if converter is not None and melo is not None:
        return
    import torch
    from melo.api import TTS
    from openvoice.api import ToneColorConverter

    torch_module = torch
    device = "cpu"
    # Intel Iris Xe is an integrated GPU and is not a CUDA device.
    # Limit CPU threads to leave RAM/CPU headroom for Windows and the UI.
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    ensure_checkpoints(progress)
    progress(0.34, desc=f"Loading OpenVoice V2 on {device}")
    converter_dir = CHECKPOINTS / "converter"
    converter = ToneColorConverter(str(converter_dir / "config.json"), device=device)
    converter.load_ckpt(str(converter_dir / "checkpoint.pth"))
    progress(0.56, desc="Loading English MeloTTS base voice from MyShell S3")
    melo = TTS(language="EN", device=device, use_hf=False)
    # MeloTTS normally loads bert-base-uncased through the Hugging Face Hub.
    # Disable that optional contextual feature so this build does not need Hub access.
    # The trade-off can be a small reduction in pronunciation/prosody quality.
    melo.hps.data.disable_bert = True


def load_source_embedding(speaker):
    if speaker not in source_embeddings:
        filename = speaker.lower().replace("_", "-") + ".pth"
        path = CHECKPOINTS / "base_speakers" / "ses" / filename
        if not path.is_file():
            raise RuntimeError(f"Missing base-speaker embedding: {path}")
        source_embeddings[speaker] = torch_module.load(
            str(path), map_location=device
        ).to(device)
    return source_embeddings[speaker]


def generate_voice(text, reference_audio, speaker, speed, consent, progress=gr.Progress()):
    text = (text or "").strip()
    if not consent:
        raise gr.Error("Confirm you own this voice or have the speaker's explicit permission.")
    if not text:
        raise gr.Error("Please enter English text.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Maximum script length is {MAX_CHARS:,} characters.")
    if not reference_audio:
        raise gr.Error("Please upload a clean reference voice recording.")
    allowed = {"EN-Default", "EN-US", "EN-BR", "EN_INDIA", "EN-AU"}
    if speaker not in allowed:
        raise gr.Error("Choose one of the available English accents.")

    chunks = split_text(text)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    final_path = OUTPUTS / f"voice_clone_{uuid.uuid4().hex[:10]}.wav"
    writer = None
    rate = None

    try:
        with lock:
            progress(0.02, desc="Preparing local voice-cloning models")
            load_models(progress)
            speaker_ids = melo.hps.data.spk2id
            if speaker not in speaker_ids:
                raise RuntimeError(f"English base accent {speaker} is unavailable.")

            progress(0.62, desc="Analyzing reference voice")
            from openvoice import se_extractor
            target_embedding, reference_cache_key = se_extractor.get_se(
                reference_audio, converter,
                target_dir=str(ROOT / "processed"), vad=True
            )
            # The target embedding is in memory now; remove temporary VAD WAVs/cache.
            reference_cache_dir = ROOT / "processed" / reference_cache_key
            if reference_cache_dir.is_dir():
                shutil.rmtree(reference_cache_dir, ignore_errors=True)
            source_embedding = load_source_embedding(speaker)

            with tempfile.TemporaryDirectory(prefix="voice_clone_") as temp:
                temp_dir = Path(temp)
                for index, chunk in enumerate(chunks):
                    progress(0.66 + 0.32 * ((index + 1) / len(chunks)),
                             desc=f"Generating chunk {index + 1}/{len(chunks)}")
                    base_file = temp_dir / f"base_{index:04d}.wav"
                    converted_file = temp_dir / f"converted_{index:04d}.wav"
                    with torch_module.inference_mode():
                        melo.tts_to_file(
                            chunk, speaker_ids[speaker], str(base_file),
                            speed=float(speed), quiet=True
                        )
                        converter.convert(
                            audio_src_path=str(base_file),
                            src_se=source_embedding,
                            tgt_se=target_embedding,
                            output_path=str(converted_file),
                            message="@MyShell",
                        )
                    audio, current_rate = sf.read(converted_file, dtype="float32")
                    if audio.ndim > 1:
                        audio = np.mean(audio, axis=1)
                    if writer is None:
                        rate = current_rate
                        writer = sf.SoundFile(
                            str(final_path), mode="w", samplerate=rate,
                            channels=1, subtype="PCM_16"
                        )
                    elif current_rate != rate:
                        raise RuntimeError("Inconsistent audio sample rates between chunks.")
                    writer.write(audio)
                    if index < len(chunks) - 1:
                        writer.write(np.zeros(int(rate * 0.18), dtype=np.float32))
                    # Free each temporary chunk before moving to the next one.
                    del audio, base_file, converted_file
                    gc.collect()

        if writer is not None:
            writer.close()
            writer = None
        minutes = sf.info(final_path).duration / 60
        return str(final_path), (
            f"Complete: {len(text):,} characters, {len(chunks)} chunks, "
            f"{minutes:.1f} minutes. Device: {device}."
        )
    except Exception as exc:
        if writer is not None:
            writer.close()
        traceback.print_exc()
        if final_path.exists():
            final_path.unlink()
        raise gr.Error(f"Voice generation failed. Check setup and first-run downloads. Details: {exc}")


with gr.Blocks(title="Local English Voice Cloner", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Local English Voice Cloner\n"
        "Clone an authorized English voice on your own computer in low-memory CPU mode. "
        "Optimized for an 8 GB RAM Intel Iris Xe laptop; the Iris Xe is not used for CUDA inference."
    )
    gr.Markdown(
        "8 GB RAM profile: 2 CPU threads, 200-character chunks and cleanup after every chunk. "
        "The first run downloads OpenVoice V2 checkpoints and the English base voice "
        "directly from MyShell S3; later generations reuse the cached files."
    )
    script = gr.Textbox(
        label="English script (up to 50,000 characters; start with 300–500)", lines=14, max_lines=24,
        max_length=MAX_CHARS, placeholder="Paste your English narration here..."
    )
    reference = gr.Audio(
        label="Reference voice recording (ideally 5–15 seconds, clean audio)", type="filepath",
        sources=["upload", "microphone"]
    )
    with gr.Row():
        speaker = gr.Dropdown(
            ["EN-Default", "EN-US", "EN-BR", "EN_INDIA", "EN-AU"],
            value="EN-Default", label="Base English accent"
        )
        speed = gr.Slider(0.80, 1.20, value=1.0, step=0.05, label="Speaking speed")
    consent = gr.Checkbox(
        label="I own this voice or have the speaker's explicit, informed permission to clone it."
    )
    button = gr.Button("Generate cloned English voice", variant="primary")
    result = gr.Audio(label="Generated narration", type="filepath")
    status = gr.Textbox(label="Status", interactive=False)
    button.click(
        generate_voice,
        inputs=[script, reference, speaker, speed, consent],
        outputs=[result, status]
    )
    gr.Markdown(
        "Generated WAV files are saved in generated_audio. The OpenVoice converter "
        "adds its built-in @MyShell watermark. Only clone voices with permission."
    )


if __name__ == "__main__":
    demo.queue(max_size=1).launch(
        server_name=os.getenv("APP_HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        inbrowser=True,
    )
