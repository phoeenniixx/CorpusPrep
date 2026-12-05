#!/usr/bin/env bash
# Sets up a Kaggle notebook with two T4 GPUs: one Ollama server per GPU, the
# two models, the package and the data. Run it from the repository root.
set -euo pipefail

# the Ollama installer unpacks with zstd, which the Kaggle image lacks
command -v zstd > /dev/null || apt-get install -y -qq zstd
curl -fsSL https://ollama.com/install.sh | sh

# One server per GPU. Both read the same model folder, so one pull serves both.
for gpu in 0 1; do
  port=$((11434 + gpu))
  CUDA_VISIBLE_DEVICES=$gpu OLLAMA_HOST=127.0.0.1:$port nohup ollama serve > "ollama_$gpu.log" 2>&1 &
  until curl -s "http://127.0.0.1:$port/api/version" > /dev/null; do sleep 1; done
  echo "ollama is up on GPU $gpu, port $port"
done

ollama pull qwen3:4b
ollama pull nomic-embed-text

pip install -q uv
uv sync
uv run python scripts/download_data.py

echo "ready. Smoke run first:"
echo "  uv run corpus-prep run --config config/kaggle_smoke.yaml --run-id smoke"
echo "then the full run:"
echo "  uv run corpus-prep run --config config/kaggle.yaml --run-id full"
echo "then pack the run for download:"
echo "  bash scripts/kaggle_pack.sh full"
