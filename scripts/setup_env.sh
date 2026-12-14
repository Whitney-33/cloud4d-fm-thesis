#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Use a Python installed under your account (the existing user Miniconda works).
PYTHON_BOOTSTRAP="${PYTHON_BOOTSTRAP:-python3}"
if [ ! -x .tools/bin/uv ]; then
  "$PYTHON_BOOTSTRAP" -m pip install --target .tools uv
fi
if [ ! -x .venv/bin/python ]; then
  .tools/bin/uv venv .venv --python 3.11
fi
.tools/bin/uv pip install --python .venv/bin/python \
  torch==2.8.0 torchvision==0.23.0 xformers==0.0.32.post2 \
  --index-url https://download.pytorch.org/whl/cu128
# CUDA wheels are already installed above. Resolve remaining locked packages
# from PyPI; headless OpenCV supports this server without system GUI libraries.
.tools/bin/uv pip install --python .venv/bin/python -r requirements.lock.txt
.tools/bin/uv pip check --python .venv/bin/python
