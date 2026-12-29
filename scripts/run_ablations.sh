#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=42
exec python -m anchorfill run --suite ablation --out runs/ablations "$@"
