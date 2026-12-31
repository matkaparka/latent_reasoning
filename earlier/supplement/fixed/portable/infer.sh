#!/usr/bin/env bash
# Use a separate scratch directory and pre-staged local model snapshots.
set -eu
case "$1" in
  q27|q4|l8) model=$1 ;;
  *) echo 'Select q27, q4 or l8' >&2; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRITON_DEFAULT_FP_FUSION=1
test -f "model_$model/tokenizer.json"
mkdir -p work meta patch
python -B precheck.py "$model"
touch "model_$model.ready"
python -B -u run4.py "$model" 0
python -B -u combine.py --once
