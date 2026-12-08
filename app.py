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


def load_models(progress, need_converter=False):
    global converter, melo, torch_module, device
    if melo is not None and (not need_converter or converter is not None):
        return
    import torch
    from melo.api import TTS

    torch_module = torch
    device = "cpu"
    # Conservative CPU settings for an 8 GB laptop with only 2 GB currently free.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if melo is None:
        progress(0.10, desc="Loading English MeloTTS base voice (CPU)")
        melo = TTS(language="EN", device=device, use_hf=False)
        melo.hps.data.disable_bert = True
    # Load the additional OpenVoice converter only for voice cloning.
    if need_converter and converter is None:
        from openvoice.api import ToneColorConverter
        ensure_checkpoints(progress)
        progress(0.42, desc="Loading OpenVoice voice-conversion model")
        converter_dir = CHECKPOINTS / "converter"
        converter = ToneColorConverter(str(converter_dir / "config.json"), device=device)
        converter.load_ckpt(str(converter_dir / "checkpoint.pth"))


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


def generate_voice(mode, text, reference_audio, speaker, speed, consent, progress=gr.Progress()):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Please enter English text.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Maximum script length is {MAX_CHARS:,} characters.")
    cloning = mode == "Voice Cloning"
    if cloning and not consent:
        raise gr.Error("Confirm you own this voice or have the speaker's explicit, informed permission.")
    if cloning and not reference_audio:
        raise gr.Error("Upload a clean reference voice recording for voice cloning.")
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
            progress(0.02, desc="Preparing local CPU speech model")
            load_models(progress, need_converter=cloning)
            speaker_ids = melo.hps.data.spk2id
            if speaker not in speaker_ids:
                raise RuntimeError(f"English base accent {speaker} is unavailable.")

            target_embedding = None
            source_embedding = None
            if cloning:
                progress(0.48, desc="Analyzing reference voice")
                from openvoice import se_extractor
                target_embedding, reference_cache_key = se_extractor.get_se(
                    reference_audio, converter,
                    target_dir=str(ROOT / "processed"), vad=True
                )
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
                        if cloning:
                            converter.convert(
                                audio_src_path=str(base_file),
                                src_se=source_embedding,
                                tgt_se=target_embedding,
                                output_path=str(converted_file),
                                message="@MyShell",
                            )
                            audio_file = converted_file
                        else:
                            audio_file = base_file
                    audio, current_rate = sf.read(audio_file, dtype="float32")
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
            f"{minutes:.1f} minutes. Mode: {'voice cloning' if cloning else 'standard TTS'}. Device: {device}."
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
        "Run English text-to-speech or clone an authorized voice locally in CPU mode. "
        "Designed for an 8 GB RAM Intel Iris Xe laptop; Iris Xe is not used for CUDA inference."
    )
    gr.Markdown(
        "Low-memory profile: one CPU thread, 200-character chunks and cleanup after each chunk. "
        "Standard TTS loads only MeloTTS. Voice Cloning additionally loads OpenVoice and needs more RAM. "
        "The first run downloads model files directly from MyShell; later runs reuse cached files. "
        "With only 2 GB free RAM, begin with a very short test and close other applications."
    )
    script = gr.Textbox(
        label="English script (up to 50,000 characters; start with 300–500)", lines=14, max_lines=24,
        max_length=MAX_CHARS, placeholder="Paste your English narration here..."
    )
    mode = gr.Radio(
        ["Standard TTS", "Voice Cloning"], value="Standard TTS",
        label="Generation mode",
        info="Standard TTS uses less memory. Voice Cloning loads an additional model."
    )
    reference = gr.Audio(
        label="Reference voice recording (required only for Voice Cloning; 5–15 seconds)",
        type="filepath", sources=["upload", "microphone"]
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
    button = gr.Button("Generate English audio", variant="primary")
    result = gr.Audio(label="Generated narration", type="filepath")
    status = gr.Textbox(label="Status", interactive=False)
    button.click(
        generate_voice,
        inputs=[mode, script, reference, speaker, speed, consent],
        outputs=[result, status]
    )
    gr.Markdown(
        "Generated WAV files are saved in generated_audio. OpenVoice adds its built-in @MyShell watermark "
        "to cloned audio. Only clone voices with permission. Standard TTS does not require a reference recording."
    )


if __name__ == "__main__":
    demo.queue(max_size=1).launch(
        server_name=os.getenv("APP_HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        inbrowser=True,
    )
