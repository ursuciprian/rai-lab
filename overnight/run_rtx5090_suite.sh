#!/usr/bin/env bash
set -euo pipefail

WORK_ROOT="${RAI_WORK_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG="${WORK_ROOT}/results/rtx5090_suite.log"
mkdir -p "${WORK_ROOT}/results/tokenizer_ablation" "${WORK_ROOT}/results/rai300m_scaling"
exec > >(tee -a "$LOG") 2>&1

echo "=== [gen-ai-rtx-01 / RTX 5090] Suite started at $(date -u) ==="

echo "--- STAGE 1: Romanian Tokenizer Ablation (4 candidates, iso-compute) ---"
docker run --rm --gpus all --ipc=host --name rai-rtx-tok-ablation \
  -v "${WORK_ROOT}:/work" \
  -w /work/overnight \
  --entrypoint python3 \
  qwen4-qlora:local \
  -u tokenizer_ablation_rtx.py \
  --data-dir /work/data/rowiki_bpe32k \
  --out-dir /work/results/tokenizer_ablation \
  --train-docs 60000 \
  --steps 1200 \
  --batch-size 8 \
  --grad-accum 4 \
  --seq-len 1024 \
  --lr 8e-4 \
  --compile

echo "--- STAGE 2: RAI-300M Scaling Law Run (304M params, 20k steps / 655M tok, WSD) ---"
docker run --rm --gpus all --ipc=host --name rai-rtx-300m \
  -v "${WORK_ROOT}:/work" \
  -w /work/overnight \
  --entrypoint python3 \
  qwen4-qlora:local \
  -u train_rai100m.py \
  --data-dir /work/data/rowiki_bpe32k \
  --out-dir /work/results/rai300m_scaling \
  --n-layer 24 \
  --n-embd 1024 \
  --n-head 16 \
  --n-kv-head 4 \
  --ffn-hidden 2816 \
  --seq-len 1024 \
  --batch-size 8 \
  --grad-accum 4 \
  --steps 20000 \
  --lr 4e-4 \
  --schedule wsd \
  --eval-interval 500 \
  --sample-interval 2500 \
  --compile

echo "=== [gen-ai-rtx-01 / RTX 5090] Suite finished at $(date -u) ==="
