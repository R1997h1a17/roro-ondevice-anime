#!/usr/bin/env bash
# Fetch model weights from their original sources. NO weights live in this
# repository. Everything lands in models/ (gitignored); import the files
# into the app from the Gen screen (file picker or loopback import).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p models

cat <<'EOF'
======================================================================
MODELS & LICENCES — read before downloading
----------------------------------------------------------------------
1) AnimeGANv2 (bryandlee/animegan2-pytorch) — MIT.
   Photo -> anime stylisation. Weights are fetched from the upstream
   repo below. The app expects animegan.onnx / animegan.ncnn.*
   conversions; see docs/MODELS.md for the conversion steps.

2) tiny-sd (segmind/tiny-sd) and Stable Diffusion 1.5 —
   CreativeML Open RAIL-M. Commercial use is allowed WITH use-based
   restrictions (Attachment A) that you must pass on if you share or
   host the model or derivatives. This script does NOT download them
   for you: get them yourself from the source, read the licence, then
   convert/export for on-device use per docs/MODELS.md.
     tiny-sd : https://huggingface.co/segmind/tiny-sd
     SD 1.5  : https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
   The app imports a converted unet.onnx (~310 MB, original weights)
   or unet.ncnn.bin from your Downloads folder.

Do not commit any downloaded weights to a fork of this repository.
======================================================================
EOF

if [ ! -d models/animegan2-pytorch ]; then
  echo "Cloning AnimeGANv2 (MIT)…"
  git clone --depth 1 https://github.com/bryandlee/animegan2-pytorch models/animegan2-pytorch
fi
echo "AnimeGANv2 weights:"; ls -lh models/animegan2-pytorch/weights/ 2>/dev/null || true
echo
echo "Next: docs/MODELS.md — ONNX/NCNN conversion + tiny-sd import."
