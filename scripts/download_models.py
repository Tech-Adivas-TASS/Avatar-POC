"""Check the GPU, then download the weights required by the avatar demo."""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"
BASE = WEIGHTS / "LongCat-Video"
CKPT = WEIGHTS / "LongCat-Video-Avatar-1.6"

BASE_FILES = (
    "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json", "tokenizer/spiece.model",
    "text_encoder/config.json", "text_encoder/model.safetensors.index.json",
    *(f"text_encoder/model-{i:05d}-of-00005.safetensors" for i in range(1, 6)),
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
)
AVATAR_FILES = (
    "loraA/lora.safetensors", "loraB/lora.safetensors", "scheduler/scheduler_config.json",
    "vocal_separator/Kim_Vocal_2.onnx", "vocal_separator/download_checks.json",
    "vocal_separator/mdx_model_data.json", "vocal_separator/vr_model_data.json",
    "whisper-large-v3/config.json", "whisper-large-v3/preprocessor_config.json",
    "whisper-large-v3/model.safetensors",
)


def model_files(int8):
    if int8:
        dit_files = (
            "base_model_int8/config.json", "base_model_int8/quantization_config.json",
            "base_model_int8/quantized_model.safetensors.index.json",
            *(f"base_model_int8/quantized_model-{i:05d}-of-00004.safetensors" for i in range(1, 5)),
        )
    else:
        dit_files = (
            "base_model/config.json", "base_model/diffusion_pytorch_model.safetensors.index.json",
            *(f"base_model/diffusion_pytorch_model-{i:05d}-of-00006.safetensors" for i in range(1, 7)),
        )
    return {BASE: BASE_FILES, CKPT: AVATAR_FILES + dit_files}


def missing_model_files(int8):
    paths = (directory / file for directory, files in model_files(int8).items() for file in files)
    return [path for path in paths if not path.is_file() or not path.stat().st_size]


def check(int8):
    if sys.platform != "linux":
        sys.exit("Use Linux or WSL2 Ubuntu for real inference. Nothing downloaded.")
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is missing. Run bash setup.sh and activate .venv. Nothing downloaded.")
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU detected. Nothing downloaded.")

    gpu = torch.cuda.get_device_properties(0)
    vram = gpu.total_memory / 1024**3
    print(f"GPU: {gpu.name}, {vram:.1f} GiB visible VRAM")
    if gpu.major not in (8, 9):
        sys.exit("Use an Ampere, Ada or Hopper GPU with the CUDA 12.4 stack. Nothing downloaded.")
    # Allow for the driver reserving a small part of the card's advertised VRAM.
    if vram < 46:
        sys.exit("Use an 80 GB GPU, or try experimental INT8 on a 48 GB GPU. Nothing downloaded.")
    if vram < 78 and not int8:
        sys.exit("Use an 80 GB GPU for BF16. For experimental 48 GB INT8, export LONGCAT_INT8=1. Nothing downloaded.")

    free = shutil.disk_usage(WEIGHTS if WEIGHTS.exists() else ROOT).free / 1e9
    print(f"Free disk: {free:.0f} GB. Start with 150–200 GB free for setup and model files.")
    if free < 150:
        print("Disk space is below the recommendation. Resuming a partial download can require less space.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check hardware without downloading weights")
    args = parser.parse_args()
    int8 = os.environ.get("LONGCAT_INT8") == "1"
    check(int8)
    if args.check_only:
        return

    from huggingface_hub import snapshot_download

    for directory, files in model_files(int8).items():
        repo = f"meituan-longcat/{directory.name}"
        print(f"Downloading {repo} to {directory}", flush=True)
        snapshot_download(repo_id=repo, local_dir=directory, allow_patterns=files)
    missing = missing_model_files(int8)
    if missing:
        sys.exit("Incomplete download. Re-run this command. Missing files:\n" + "\n".join(map(str, missing)))
    print("Weights ready. Start the app with python app.py.")


if __name__ == "__main__":
    main()
