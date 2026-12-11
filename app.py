"""Tamixa avatar demo: photo + text -> talking video (LongCat-Video-Avatar 1.6).
Run `python app.py --mock` for a laptop-safe flow with no GPU/model/API calls."""
import argparse
import base64
import binascii
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import uuid
import wave
from email.message import Message
from pathlib import Path

from scripts.download_models import CKPT, missing_model_files

ROOT = Path(__file__).parent.resolve()
OUT = ROOT / "outputs"
LONGCAT_DIR = ROOT / "LongCat-Video"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
VOICES = ["Kore", "Puck", "Charon", "Zephyr", "Leda", "Fenrir"]
INFERENCE_SCRIPT = LONGCAT_DIR / "run_demo_avatar_single_audio_to_video.py"
MOCK = False

os.environ.setdefault("GRADIO_TEMP_DIR", str(OUT / "gradio"))
import gradio as gr


def _load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _write_wav(path, pcm, rate=24000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def _save_gemini_audio(path, data, mime_type):
    if not isinstance(data, bytes) or not data:
        raise gr.Error("Gemini returned empty audio. Try a short line of Tamil or English text.")

    mime = Message()
    mime["Content-Type"] = mime_type or "application/octet-stream"
    content_type = mime.get_content_type()
    if content_type in {"audio/l16", "audio/pcm"}:
        # Gemini's raw audio uses little-endian signed 16-bit PCM.
        if (mime.get_param("rate", "24000") != "24000"
                or mime.get_param("channels", "1") != "1"
                or mime.get_param("codec", "pcm").lower() != "pcm"
                or len(data) % 2):
            raise gr.Error("Gemini returned invalid PCM. Expected 24 kHz, 16-bit mono audio.")
        _write_wav(path, data)
    elif content_type in {"audio/wav", "audio/x-wav"}:
        try:
            with wave.open(io.BytesIO(data), "rb") as wav:
                frame_count = wav.getnframes()
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 24000):
                    raise wave.Error("Expected 24 kHz, 16-bit mono audio")
                if not frame_count or len(wav.readframes(frame_count)) != frame_count * 2:
                    raise wave.Error("Empty or truncated audio")
        except (EOFError, wave.Error) as exc:
            raise gr.Error(f"Gemini returned an invalid WAV file ({exc}).") from None
        path.write_bytes(data)
    else:
        raise gr.Error(f"Gemini returned an unsupported audio type ({content_type}).")


def make_audio(text, voice, path):
    if MOCK:  # no API call: 2s tone
        pcm = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 24000))) for i in range(48000))
        _write_wav(path, pcm)
        return
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise gr.Error("GEMINI_API_KEY is not set. Export it or put it in .env (see README).")
    from google import genai
    from google.genai import errors, types
    from httpx import HTTPError

    model = os.environ.get("GEMINI_TTS_MODEL") or DEFAULT_TTS_MODEL
    voice = voice or os.environ.get("GEMINI_TTS_VOICE") or "Kore"
    try:
        with genai.Client(api_key=key, vertexai=False, http_options={"api_version": "v1beta"}) as client:
            if model in {"gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"}:
                response = client.interactions.create(
                    model=model,
                    input=[{"type": "user_input", "content": [{"type": "text", "text": text}]}],
                    response_format={"type": "audio"},
                    generation_config={"speech_config": [{"voice": voice}]},
                )
                audio = response.output_audio
                data = base64.b64decode(audio.data or "", validate=True) if audio else b""
            else:
                response = client.models.generate_content(
                    model=model, contents=f"Read aloud in the original language:\n\n{text}",
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice),
                        )),
                    ),
                )
                audio = next((part.inline_data for part in response.parts or []
                              if part.inline_data and part.inline_data.data), None)
                data = audio.data if audio else b""
    except errors.APIError as exc:
        raise gr.Error(f"Gemini TTS failed for {model} (HTTP {exc.code}). Check your API key, "
                       "quota and model access.") from None
    except HTTPError:
        raise gr.Error("Could not reach Gemini. Check your connection and try again.") from None
    except binascii.Error:
        raise gr.Error("Gemini returned malformed audio data.") from None

    _save_gemini_audio(path, data, audio.mime_type if audio else None)


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def mock_video(image, audio, dest):
    with wave.open(str(audio), "rb") as speech:
        duration = speech.getnframes() / speech.getframerate()
    cmd = [_ffmpeg(), "-y", "-loop", "1", "-i", image, "-t", str(duration),
           "-c:v", "libx264", "-tune", "stillimage", "-vf", "scale=480:-2,format=yuv420p", str(dest)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise gr.Error("Mock ffmpeg failed: " + r.stderr[-400:])


def check_longcat():
    if not INFERENCE_SCRIPT.is_file():
        raise gr.Error("The LongCat inference script is missing. Run bash setup.sh on Linux or WSL2 Ubuntu.")
    if not shutil.which("ffmpeg"):
        raise gr.Error("LongCat requires system FFmpeg on PATH. See README.md for the install command.")

    int8 = os.environ.get("LONGCAT_INT8") == "1"
    missing = missing_model_files(int8)
    if missing:
        paths = ", ".join(str(path.relative_to(ROOT)) for path in missing[:4])
        raise gr.Error(f"LongCat weights are missing or incomplete ({paths}). Run python scripts/download_models.py.")

    return int8


def real_video(image, audio, prompt, resolution, job, int8):
    # Avatar 1.6 renders 93 frames at 25 fps, then adds 80 frames per continuation.
    with wave.open(str(audio), "rb") as speech:
        audio_frames = math.ceil(speech.getnframes() * 25 / speech.getframerate())
    segments = 1 + math.ceil(max(0, audio_frames - 93) / 80)

    (LONGCAT_DIR / "audio_temp_file" / "vocals").mkdir(parents=True, exist_ok=True)
    job = job.resolve()
    out_dir = job / "result"
    out_dir.mkdir(parents=True)
    cfg = job / "input.json"
    cfg.write_text(json.dumps({"prompt": prompt or "", "cond_image": str(Path(image).resolve()),
                               "cond_audio": {"person1": str(Path(audio).resolve())}},
                              ensure_ascii=False), encoding="utf-8")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
           str(INFERENCE_SCRIPT), "--context_parallel_size=1", f"--num_segments={segments}",
           f"--checkpoint_dir={CKPT}", "--stage_1=ai2v", f"--input_json={cfg}", f"--output_dir={out_dir}",
           f"--resolution={resolution}", "--use_distill", "--lora_path", str(CKPT / "loraB" / "lora.safetensors"),
           "--model_type", "avatar-v1.6", "--mix_steps=4", "--mix_alpha=1.0"]
    if int8:
        cmd.append("--use_int8")

    log = job / "log.txt"
    try:
        with log.open("wb") as output:
            result = subprocess.run(cmd, cwd=LONGCAT_DIR, stdout=output, stderr=subprocess.STDOUT)
    except OSError as exc:
        raise gr.Error(f"Could not launch LongCat ({exc}). Log file is at {log}.") from None
    if result.returncode:
        with log.open("rb") as output:
            output.seek(max(0, log.stat().st_size - 8192))
            tail = output.read().decode("utf-8", errors="replace")
        detail = tail.split("ChildFailedError")[0].strip()[-1200:] or tail.strip()[-1200:]
        raise gr.Error(f"LongCat exited with code {result.returncode}. Log file is at {log}.\n{detail}")
    filename = "ai2v_demo_1.mp4" if segments == 1 else f"video_continue_{segments}.mp4"
    final = out_dir / filename
    if not final.is_file():
        raise gr.Error(f"LongCat did not produce {filename}. Log file is at {log}.")
    return final


def _merge_speech(video, audio, dest):
    # Use the same WAV that drove the animation, starting at the first frame.
    cmd = [_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
           "-i", str(video), "-i", str(audio), "-map", "0:V:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", str(dest)]
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise gr.Error("Could not merge speech with the rendered video. " + result.stderr.strip()[-600:])


def _validate_mp4(path):
    cmd = [_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
           "-abort_on", "empty_output_stream", "-f", "mov", "-i", str(path),
           "-map", "0:V:0", "-map", "0:a:0", "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise gr.Error("The rendered MP4 must contain decodable video and audio. " + result.stderr.strip()[-600:])


def generate(image, text, voice, prompt, resolution, progress=gr.Progress()):
    if not image:
        raise gr.Error("Upload a photograph first.")
    text = (text or "").strip()
    if not text:
        raise gr.Error("Enter the text you want the avatar to say.")
    int8 = check_longcat() if not MOCK else False
    job = OUT / f"job_{uuid.uuid4().hex}"
    job.mkdir(parents=True)
    audio = job / "speech.wav"
    t0 = time.monotonic()
    progress(0, desc="Generating speech")
    make_audio(text, voice, audio)
    progress(0.5, desc="Rendering talking video")
    if MOCK:
        rendered = job / "mock.mp4"
        mock_video(image, audio, rendered)
    else:
        rendered = real_video(image, audio, prompt, resolution, job, int8)
    progress(0.9, desc="Merging speech and video")
    final = job / "talking-avatar.mp4"
    _merge_speech(rendered, audio, final)
    _validate_mp4(final)
    elapsed = time.monotonic() - t0
    timing = f"Generation time {elapsed:.1f}s" + (" (mock mode)" if MOCK else "")
    return str(final), gr.DownloadButton(value=str(final), visible=True), timing


def build():
    with gr.Blocks(title="Tamixa Avatar Demo") as ui:
        gr.Markdown("# Tamixa Avatar Demo" + ("  \n**MOCK MODE** - no model, no API calls." if MOCK else ""))
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="filepath", label="1. Photograph (synthetic adult only)")
                text = gr.Textbox(label="2. Text (Tamil or English)", lines=4, placeholder="வணக்கம்! எப்படி இருக்கிறீர்கள்?")
                default_voice = os.environ.get("GEMINI_TTS_VOICE") or "Kore"
                voices = list(dict.fromkeys([*VOICES, default_voice]))
                voice = gr.Dropdown(voices, value=default_voice, label="Gemini voice")
                prompt = gr.Textbox(label="Scene prompt", value="A person is talking naturally to the camera, speaking and smiling, in a bright room.")
                res = gr.Radio(["480p", "720p"], value="480p", label="Resolution")
                go = gr.Button("Generate talking video", variant="primary")
            with gr.Column():
                vid = gr.Video(label="Generated video", show_download_button=False)
                download = gr.DownloadButton("Download MP4", visible=False)
                timing = gr.Markdown()
        go.click(generate, [img, text, voice, prompt, res], [vid, download, timing], concurrency_limit=1)
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="fake TTS + fake video, no GPU needed")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    _load_env()
    MOCK = a.mock or os.environ.get("MOCK_MODE") == "1"
    OUT.mkdir(exist_ok=True)
    build().queue().launch(server_name="127.0.0.1", server_port=a.port, share=False)
