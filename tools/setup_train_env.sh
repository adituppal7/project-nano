#!/usr/bin/env bash
# Training environment for tools/train_lora.py, on Windows (Git Bash), one download at a time.
#   bash tools/setup_train_env.sh
# 1. venv at tools/.venv-train with PyTorch (CUDA 12.6 build) + transformers, peft,
#    accelerate, bitsandbytes
# 2. the original Qwen2.5-1.5B-Instruct weights at C:/dev/models/Qwen2.5-1.5B-Instruct
# Downloads run sequentially: on this connection, parallel downloads drop.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV=/c/dev/uv/uv.exe
VENV="$ROOT/tools/.venv-train"
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=1

echo "== venv"
[ -x "$VENV/Scripts/python.exe" ] || "$UV" venv "$VENV" --python /c/dev/uv/python/cpython-3.12-windows-x86_64-none/python.exe -q
export VIRTUAL_ENV="$VENV"

echo "== torch (CUDA 12.6 build)"
for i in 1 2 3 4 5 6; do
  "$UV" pip install -q torch --index-url https://download.pytorch.org/whl/cu126 && break
  echo "   attempt $i failed, retrying"; done

echo "== training libraries"
for i in 1 2 3; do
  "$UV" pip install -q transformers peft accelerate bitsandbytes && break
  echo "   attempt $i failed, retrying"; done
# Windows Smart App Control blocks native files with no reputation yet. regex
# 2026.9.29 (days old in Oct 2026) was blocked; 2025.10.22 is the oldest version
# transformers 5.x accepts and loads fine. Pin it.
"$UV" pip install -q "regex==2025.10.22"

echo "== model weights"
M=/c/dev/models/Qwen2.5-1.5B-Instruct
BASE=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main
mkdir -p "$M"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt; do
  [ -s "$M/$f" ] || curl -sL -o "$M/$f" "$BASE/$f"; done
F="$M/model.safetensors"; N=3087467144
for i in $(seq 1 80); do
  s=$(stat -c%s "$F" 2>/dev/null || echo 0); [ "$s" -ge "$N" ] && break
  curl -sL -C - --speed-limit 20000 --speed-time 30 -o "$F" "$BASE/model.safetensors"; done
echo "   size $(stat -c%s "$F") (want $N)"
echo "   sha256 $(sha256sum "$F" | cut -c1-64)"
echo "   want   dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"

echo "== check"
"$VENV/Scripts/python.exe" -c "
import torch, transformers, peft, bitsandbytes
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
print('transformers', transformers.__version__, '| peft', peft.__version__, '| bitsandbytes', bitsandbytes.__version__)
"
