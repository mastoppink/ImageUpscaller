#!/usr/bin/env bash
# Install AI dependencies for ImageUpscaller (landscape: Real-ESRGAN + SwinIR).
# Usage:
#   ./scripts/install-ai.sh            # CPU torch (slow, for testing)
#   ./scripts/install-ai.sh cuda       # CUDA torch (recommended, needs NVIDIA GPU)
set -euo pipefail

MODE="${1:-cpu}"
echo "Installing AI dependencies (mode: $MODE)..."

if [ "$MODE" = "cuda" ]; then
  echo "Install PyTorch 2.4.1 CUDA (cu124, known-good dengan BasicSR 1.4.2)..."
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
else
  echo "Install PyTorch 2.4.1 CPU..."
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
fi

pip install realesrgan basicsr opencv-python numpy timm Pillow pyyaml tqdm lmdb yapf scikit-image

echo ""
echo "Selesai. Model AI diunduh otomatis saat pertama dipakai:"
echo "  python -m imageupscaller --list-ai-models"
echo "  python -m imageupscaller foto.jpg --engine ai --ai-model realesrgan-x4plus"
echo ""
echo "Untuk SwinIR, clone repo resminya (atau pakai --ai-auto-install):"
echo "  git clone https://github.com/JingyunLiang/SwinIR.git ~/.cache/imageupscaller/swinir"
