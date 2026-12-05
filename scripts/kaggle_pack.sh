#!/usr/bin/env bash
# Packs one run, the model answer cache and the Ollama logs into
# /kaggle/working/<run id>.tar.gz. Run it from the repository root.
#   bash scripts/kaggle_pack.sh full
set -euo pipefail

run=${1:?give the run id, for example: bash scripts/kaggle_pack.sh full}
out=$(dirname "$PWD")/$run.tar.gz
tar czf "$out" "runs/$run" cache $(ls ollama_*.log 2> /dev/null)
echo "wrote $out, $(du -h "$out" | cut -f1)"
