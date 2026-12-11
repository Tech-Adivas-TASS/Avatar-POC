#!/usr/bin/env bash
# Linux / WSL2 with NVIDIA GPU. Run: bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != Linux ]]; then
    echo "Run this script on Linux or WSL2 Ubuntu for real inference." >&2
    exit 1
fi
for tool in git python3 nvidia-smi nvcc ffmpeg; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. Install the GPU setup prerequisites in README.md." >&2
        exit 1
    fi
done
nvidia-smi -L
python3 -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else "Use Python 3.10–3.12 for GPU setup.")'

if [[ ! -d LongCat-Video ]]; then
    git clone --depth 1 --branch main https://github.com/meituan-longcat/LongCat-Video.git
fi
if [[ ! -f LongCat-Video/run_demo_avatar_single_audio_to_video.py ]]; then
    echo "LongCat-Video is missing the official inference script. Check the clone." >&2
    exit 1
fi

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
python -m pip install ninja packaging setuptools wheel psutil==6.0.0
MAX_JOBS="${MAX_JOBS:-4}" python -m pip install --no-build-isolation flash-attn==2.7.4.post1
python -m pip install -r requirements-demo.txt -r LongCat-Video/requirements.txt \
    -r LongCat-Video/requirements_avatar.txt sentencepiece 'accelerate==1.6.0'
echo "Setup done. Activate .venv and run python scripts/download_models.py."
