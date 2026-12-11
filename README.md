# Tamixa Avatar Demo

Turn a synthetic adult photo and Tamil or English text into a talking-avatar MP4. Gemini generates the speech, and LongCat-Video-Avatar 1.6 uses it to animate the photo. Gradio listens on `127.0.0.1` with public sharing disabled.

## Real demo on a GPU machine

Use Linux or **WSL2 Ubuntu** on Windows. Prefer an **80 GB NVIDIA GPU** such as an A100 or H100 for the default BF16 run. **48 GB with INT8 is experimental**. Cards with 24 GB are outside the supported demo setup. Start with **150–200 GB of free disk**. Use Python 3.10–3.12 and an NVIDIA driver compatible with CUDA 12.4.

Install the [CUDA 12.4 toolkit](https://developer.nvidia.com/cuda-12-4-0-download-archive) so that `nvcc` is available for FlashAttention. On WSL2, use the NVIDIA driver on the Windows host and the toolkit-only package `cuda-toolkit-12-4` inside Ubuntu. [NVIDIA CUDA 12.4 WSL guide](https://docs.nvidia.com/cuda/archive/12.4.0/wsl-user-guide/index.html)

Replace `YOUR_ORG` with the GitHub organization that hosts the standalone demo. Run these commands on the GPU machine.

```bash
git clone https://github.com/YOUR_ORG/tamixa-avatar-demo.git
cd tamixa-avatar-demo
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h .
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-dev build-essential ffmpeg libsndfile1 libgl1
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
bash setup.sh
source .venv/bin/activate
python scripts/download_models.py --check-only
python scripts/download_models.py
```

For a 48 GB GPU, run `export LONGCAT_INT8=1` before the hardware check, download and launch. On a machine with several GPUs, set `CUDA_VISIBLE_DEVICES` to the index of the intended GPU before the hardware check and launch.

The download command fetches the required files from the official base and Avatar 1.6 repositories. It puts them in `weights/LongCat-Video/` and `weights/LongCat-Video-Avatar-1.6/`, which the app finds automatically. If interrupted, rerun the same command and keep the `.cache/huggingface` directories inside `weights/` so Hugging Face can reuse download state. [Base weights](https://huggingface.co/meituan-longcat/LongCat-Video) · [Avatar 1.6 weights](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6)

Copy the sample config, set your Gemini API key in `.env`, then launch.

```bash
cp .env.example .env
# Edit .env and replace the GEMINI_API_KEY placeholder with your key.
python app.py
```

The default model is `gemini-3.8-flash-tts`, which supports both Tamil and English. Set `GEMINI_TTS_MODEL` to override it. `GEMINI_TTS_VOICE` sets the initial voice in the dropdown. [Gemini speech generation](https://ai.google.dev/gemini-api/docs/speech-generation)

### First 3–5 second clip

1. Open <http://127.0.0.1:7860> and upload a synthetic adult portrait. Keep the resolution at **480p**.
2. Enter a line such as `வணக்கம்! எப்படி இருக்கிறீர்கள்?` and click **Generate talking video**. Gemini synthesizes the speech, and LongCat renders enough segments to cover it. Longer lines take more time to render.
3. After rendering, the app merges the same speech used to animate the portrait into the final MP4. Play it in the preview or click **Download MP4** to save it. On inference failure, check `outputs/job_*/log.txt`.

The app runs the [official LongCat single-avatar script](https://github.com/meituan-longcat/LongCat-Video/blob/main/run_demo_avatar_single_audio_to_video.py) in its own checkout, using a single GPU and one queued video job at a time.

## Laptop mock mode

The mock uses a tone and a still image in an MP4. It makes no Gemini calls and needs only the demo dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python app.py --mock
```

On native Windows, use PowerShell with Python 3.10–3.12 on `PATH`.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
.\.venv\Scripts\python.exe app.py --mock
```
