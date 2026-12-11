#!/usr/bin/env bash
# One-shot bootstrap for a fresh cloud GPU box (Ubuntu 22.04 recommended, NVIDIA driver preinstalled).
# Run from the repo root:  bash scripts/bootstrap_gpu.sh [--skip-download]
# Optional env: LONGCAT_INT8=1 (48 GB GPU), HF_TOKEN (if Hugging Face asks for auth), MAX_JOBS (flash-attn build).
#
# NVIDIA Brev setup note (brev.dev):
#   1. Create an instance with ONE 80 GB GPU (A100/H100). Check per-GPU VRAM, not the multi-GPU total.
#   2. Set the disk to 200 GB or more; the default is often too small for the weights.
#   3. Choose an Ubuntu 22.04 image with the NVIDIA driver preinstalled. A VM image is safest;
#      a container image may lack sudo/apt rights or a persistent ~/.bashrc.
#   4. Connect with `brev shell <instance>` or plain SSH, then clone the repo and run this script in tmux.
#   5. To reach the app, tunnel with `brev port-forward <instance> -p 7860:7860` or
#      `ssh -L 7860:127.0.0.1:7860 ...`. The app only listens on 127.0.0.1.
#   6. Stop or delete the instance when finished; GPU time is billed while it runs.
#   Brev's CLI and image options change over time, so verify these steps against its current docs.
set -euo pipefail
cd "$(dirname "$0")/.."

SKIP_DOWNLOAD=0
[[ "${1:-}" == "--skip-download" ]] && SKIP_DOWNLOAD=1

CUDA_HOME=/usr/local/cuda-12.4
SUDO=""
[[ $EUID -ne 0 ]] && SUDO="sudo"

[[ "$(uname -s)" == Linux ]] || { echo "Run this on the Linux GPU box." >&2; exit 1; }
. /etc/os-release
[[ "$ID" == ubuntu ]] || { echo "Ubuntu only (found $ID)." >&2; exit 1; }
echo "OS: $PRETTY_NAME"

# The cloud image must already provide the NVIDIA driver; this script does not install one.
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "No working NVIDIA driver. Pick a GPU image with drivers preinstalled." >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h . | tail -1
FREE_GB=$(df -P --output=avail -BG . | tail -1 | tr -dc '0-9')
(( FREE_GB >= 150 )) || echo "WARNING: only ${FREE_GB} GB free; 150-200 GB recommended."

echo "== System packages =="
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y git python3 python3-venv python3-dev build-essential \
    ffmpeg libsndfile1 libgl1 curl ca-certificates tmux

echo "== CUDA 12.4 toolkit (nvcc, needed to build FlashAttention) =="
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    REPO="ubuntu${VERSION_ID//./}"
    curl -fsSLO "https://developer.download.nvidia.com/compute/cuda/repos/${REPO}/x86_64/cuda-keyring_1.1-1_all.deb"
    $SUDO dpkg -i cuda-keyring_1.1-1_all.deb
    rm -f cuda-keyring_1.1-1_all.deb
    $SUDO apt-get update
    $SUDO apt-get install -y cuda-toolkit-12-4
fi
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
nvcc --version | tail -1

# Persist for later shells (idempotent).
MARK="# tamixa-avatar cuda"
if ! grep -q "$MARK" ~/.bashrc 2>/dev/null; then
    {
        echo "$MARK"
        echo "export CUDA_HOME=$CUDA_HOME"
        echo 'export PATH="$CUDA_HOME/bin:$PATH"'
    } >> ~/.bashrc
fi

echo "== Python env, LongCat-Video, dependencies =="
bash setup.sh
source .venv/bin/activate

[[ -f .env ]] || cp .env.example .env

if [[ -n "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN   # huggingface_hub reads this automatically
fi

echo "== Hardware check =="
python scripts/download_models.py --check-only

if (( SKIP_DOWNLOAD )); then
    echo "Skipped download. Run: python scripts/download_models.py"
else
    echo "== Downloading weights (resumable; rerun this script if it is interrupted) =="
    python scripts/download_models.py
fi

cat <<'EOF'

Bootstrap done. Next:
  1. Edit .env and set GEMINI_API_KEY.
  2. source .venv/bin/activate && python app.py
  3. The app binds to 127.0.0.1 only. From your laptop, tunnel it:
       ssh -L 7860:127.0.0.1:7860 <user>@<box-ip>
     then open http://127.0.0.1:7860
Tip: run the download/app inside tmux so an SSH drop doesn't kill it.
EOF
