#!/bin/bash
# E5b缓存顺序预热（避免编排器线程stall）：random_flowstate(pca8)/random_tirex2(pca32) × DS02/DS04/HPTLPT（HPC已就绪跳过）
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
for fam in DS02 DS04 HPTLPT; do
  for bk in random_flowstate random_tirex2; do
    pca=32; [ "$bk" = "random_flowstate" ] && pca=8
    if [ -f "$OUT/cache/$fam/$bk.tokens.npy" ]; then echo "[seq] skip $fam $bk (exists)"; continue; fi
    echo "[seq] build $fam $bk pca$pca start $(date)"
    $PY scripts/e0_pca_warm.py "$fam" "$bk" "$pca"
    echo "[seq] build $fam $bk exit=$? $(date)"
  done
done
echo "[seq] E5B_PREWARM_SEQ_DONE $(date)"
touch "$OUT/markers_stage2/e5b_prewarm.done"
