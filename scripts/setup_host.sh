#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON_BIN:-python3.11}" -m venv .venv
.venv/bin/python -m pip install --upgrade pip 'setuptools<81' wheel
.venv/bin/python -m pip install 'numpy==1.26.4' cython
.venv/bin/python -m pip install --no-build-isolation 'fastdtw==0.3.4'
.venv/bin/python -m pip install --no-deps 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements/host.txt 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu'
.venv/bin/python -m playwright install chromium
.venv/bin/python -m pip check
