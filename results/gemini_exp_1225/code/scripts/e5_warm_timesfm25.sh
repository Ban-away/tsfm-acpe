#!/bin/bash
# E5预备：预热可用骨干timesfm25 PCA-32缓存（chronos2/random已全）。GPU0。
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
cd "$CODE"
for f in DS02 DS04 HPC HPTLPT; do
  echo "[warm] timesfm25 $f start $(date)"
  $PY scripts/e0_pca_warm.py "$f" timesfm25
  echo "[warm] timesfm25 $f exit=$? $(date)"
done
echo "[warm] timesfm25 ALL DONE $(date)"
