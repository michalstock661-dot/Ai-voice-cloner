import os
import re
import tempfile
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

MAX_CHARS = 50_000
VOICE_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
MUSIC_MODEL = "facebook/musicgen-small"

_tts = None
_music = None
_music_processor = None


def load_tts():
    global _tts
    if _tts is None:
        if os.getenv("COQUI_TOS_AGREED", "").lower() not in {"1", "true", "yes"}:
            raise gr.Error("Set COQUI_TOS_AGREED=1 after reviewing and accepting the Coqui model terms.")
        from TTS.api import TTS
        _tts = TTS(VOICE_MODEL, gpu=True)
    return _tts


def split_text(text, limit=240):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        raise gr.Error("Enter English text first.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Text is too long. Maximum: {MAX_CHARS:,} characters.")
    # Prefer sentence boundaries, then word boundaries.
    chunks, remaining = [], text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        cut = max(remaining.rfind(". ", 0, limit), remaining.rfind("? ", 0, limit),
                  remaining.rfind("! ", 0, limit), remaining.rfind("; ", 0, limit))
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        else:
            cut += 1
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    return [c for c in chunks if c]


def clone_speech(text, reference_audio, consent, progress=gr.Progress()):
    if not consent:
        raise gr.Error("Confirm that you own this voice or have the speaker's explicit permission.")
    if reference_audio is None:
        raise gr.Error("Upload a clean reference recording of the authorized speaker.")
    model = load_tts()
    chunks = split_text(text)
    sr = 24000
    outputs = []
    workdir = Path(tempfile.mkdtemp(prefix="voice_studio_"))
    try:
        for i, chunk in enumerate(chunks):
            progress((i + 1) / len(chunks), desc=f"Generating speech chunk {i+1}/{len(chunks)}")
            wav = model.tts(text=chunk, speaker_wav=reference_audio, language="en")
            outputs.append(np.asarray(wav, dtype=np.float32))
        # Short silence between chunks reduces audible joins.
        silence = np.zeros(int(sr * 0.18), dtype=np.float32)
        merged = []
        for i, wav in enumerate(outputs):
            if i:
                merged.append(silence)
            merged.append(wav)
        audio = np.concatenate(merged) if merged else np.zeros(1, dtype=np.float32)
        out = workdir / "cloned_english_voice.wav"
        sf.write(out, audio, sr)
        duration = len(audio) / sr
        return str(out), f"Done: {len(text):,} characters, {len(chunks)} chunks, approximately {duration/60:.1f} minutes."
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"Speech generation failed: {e}")


def load_music_model():
    global _music, _music_processor
    if _music is None:
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
        _music_processor = AutoProcessor.from_pretrained(MUSIC_MODEL)
        _music = MusicgenForConditionalGeneration.from_pretrained(MUSIC_MODEL)
        if torch.cuda.is_available():
            _music = _music.to("cuda")
    return _music_processor, _music


def generate_music(prompt, seconds, instrumental_only, progress=gr.Progress()):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Describe the original music you want to create.")
    if len(prompt) > 500:
        raise gr.Error("Music prompt must be 500 characters or fewer.")
    if not instrumental_only:
        raise gr.Error("This demo is configured for instrumental music only.")
    if seconds > 60:
        raise gr.Error("Maximum generation length in this version is 60 seconds.")
    try:
        import torch
        processor, model = load_music_model()
        progress(0.2, desc="Preparing MusicGen")
        inputs = processor(text=[prompt], padding=True, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        max_new_tokens = int(seconds * 50)  # MusicGen uses roughly 50 audio tokens/sec.
        with torch.no_grad():
            audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens)
        audio = audio_values[0, 0].detach().cpu().numpy()
        sample_rate = model.config.audio_encoder.sampling_rate
        out = Path(tempfile.mkdtemp(prefix="music_studio_")) / "original_instrumental.wav"
        sf.write(out, audio, sample_rate)
        return str(out), f"Generated an original prompt-based instrumental clip ({len(audio)/sample_rate:.1f}s)."
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"Music generation failed: {e}")


with gr.Blocks(title="English Voice & Music Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎙️ English Voice & Music Studio\nClone an authorized English voice, create long-form narration, and generate original instrumental music.")
    with gr.Tab("English Voice Cloner"):
        gr.Markdown("### Long-form voice generation\nPaste up to **50,000 characters**. Text is split into smaller sections and joined into one WAV file. A GPU is strongly recommended.")
        text_input = gr.Textbox(label="English script", lines=12, max_lines=24, placeholder="Paste your English narration here...", max_length=MAX_CHARS)
        audio_ref = gr.Audio(label="Voice reference recording (WAV/MP3)", type="filepath")
        consent = gr.Checkbox(label="I own this voice or have the speaker's explicit, informed permission to clone it.")
        voice_btn = gr.Button("Generate cloned English voice", variant="primary")
        voice_output = gr.Audio(label="Generated voice", type="filepath")
        voice_status = gr.Textbox(label="Status", interactive=False)
        voice_btn.click(clone_speech, inputs=[text_input, audio_ref, consent], outputs=[voice_output, voice_status])
    with gr.Tab("Original Music Generator"):
        gr.Markdown("### Prompt-to-music\nCreate original instrumental background music. Do not request copies of copyrighted songs or imitation of named living artists.")
        music_prompt = gr.Textbox(label="Music description", lines=4, placeholder="Example: warm cinematic piano, gentle strings, hopeful mood, slow tempo, no vocals")
        music_seconds = gr.Slider(5, 60, value=20, step=5, label="Duration (seconds)")
        instrumental = gr.Checkbox(value=True, label="Instrumental only (required)")
        music_btn = gr.Button("Generate original music", variant="primary")
        music_output = gr.Audio(label="Generated music", type="filepath")
        music_status = gr.Textbox(label="Status", interactive=False)
        music_btn.click(generate_music, inputs=[music_prompt, music_seconds, instrumental], outputs=[music_output, music_status])
    gr.Markdown("---\n**Responsible use:** Only clone voices with permission. Music generation creates new prompt-based clips; it is not a tool for copying existing songs. Generated files may be temporary on hosted Spaces.")


if __name__ == "__main__":
    demo.queue(max_size=4).launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
