#!/usr/bin/env bash
# ============================================================
#  VERNE - iniciar chat no Linux/macOS
# ============================================================
set -e
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec python3 app/interface.py "$@"
