import os
import tempfile
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
from gradio_client import Client

MAX_CHARS = 50_000
VOICE_API = "https://kikirilkov-voice-cloning.hf.space/"
MUSIC_MODEL = "facebook/musicgen-small"

_music = None
_music_processor = None


def clone_speech(text, reference_audio, consent, progress=gr.Progress()):
    text = (text or "").strip()
    if not consent:
        raise gr.Error("Confirm that you own this voice or have the speaker's explicit permission.")
    if not text:
        raise gr.Error("Enter English text first.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Text is too long. Maximum: {MAX_CHARS:,} characters.")
    if reference_audio is None:
        raise gr.Error("Upload a clean reference recording of the authorized speaker.")

    try:
        progress(0.15, desc="Connecting to the voice generation Space")
        client = Client(VOICE_API, verbose=False)
        progress(0.35, desc="Sending text and reference voice")
        result = client.predict(
            text,
            reference_audio,
            "en",
            api_name="/predict"
        )

        # Most Gradio Audio outputs are returned as a filepath. Handle common
        # tuple/dict output wrappers as well.
        audio_result = result
        if isinstance(result, (tuple, list)) and result:
            audio_result = result[0]
        if isinstance(audio_result, dict):
            audio_result = audio_result.get("path") or audio_result.get("url")

        if not audio_result:
            raise RuntimeError(f"The voice API returned an unexpected result: {result!r}")

        progress(1.0, desc="Voice generation complete")
        return audio_result, (
            f"Voice API returned audio for {len(text):,} characters. "
            "The external Space controls its own text limit, queue and availability."
        )
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(
            "The external voice Space could not complete the request. "
            f"Check that it is awake and that its /predict API is available. Details: {e}"
        )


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
        max_new_tokens = int(seconds * 50)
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
    gr.Markdown(
        "# 🎙️ English Voice & Music Studio\n"
        "Generate English speech through a connected public voice API and create original instrumental music."
    )
    with gr.Tab("English Voice Cloner"):
        gr.Markdown(
            "### English voice generation\n"
            "Paste up to **50,000 characters** and upload a reference recording. "
            "Voice generation is processed by an external public Hugging Face Space; "
            "its own limits, queue and uptime apply. A 50,000-character request is not guaranteed."
        )
        text_input = gr.Textbox(
            label="English script", lines=12, max_lines=24,
            placeholder="Paste your English narration here...", max_length=MAX_CHARS
        )
        audio_ref = gr.Audio(label="Voice reference recording (WAV/MP3)", type="filepath")
        consent = gr.Checkbox(
            label="I own this voice or have the speaker's explicit, informed permission to clone it."
        )
        voice_btn = gr.Button("Generate English voice", variant="primary")
        voice_output = gr.Audio(label="Generated voice", type="filepath")
        voice_status = gr.Textbox(label="Status", interactive=False)
        voice_btn.click(
            clone_speech,
            inputs=[text_input, audio_ref, consent],
            outputs=[voice_output, voice_status]
        )
    with gr.Tab("Original Music Generator"):
        gr.Markdown(
            "### Prompt-to-music\n"
            "Create original instrumental background music. Do not request copies of copyrighted songs "
            "or imitation of named living artists."
        )
        music_prompt = gr.Textbox(
            label="Music description", lines=4,
            placeholder="Example: warm cinematic piano, gentle strings, hopeful mood, slow tempo, no vocals"
        )
        music_seconds = gr.Slider(5, 60, value=20, step=5, label="Duration (seconds)")
        instrumental = gr.Checkbox(value=True, label="Instrumental only (required)")
        music_btn = gr.Button("Generate original music", variant="primary")
        music_output = gr.Audio(label="Generated music", type="filepath")
        music_status = gr.Textbox(label="Status", interactive=False)
        music_btn.click(
            generate_music,
            inputs=[music_prompt, music_seconds, instrumental],
            outputs=[music_output, music_status]
        )
    gr.Markdown(
        "---\n**Responsible use:** Only clone voices with permission. "
        "Music generation creates new prompt-based clips, not copies of existing songs. "
        "The connected voice service is third-party and may be unavailable or rate-limited."
    )


if __name__ == "__main__":
    demo.queue(max_size=4).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860"))
    )
