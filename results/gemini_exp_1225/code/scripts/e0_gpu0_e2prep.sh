#!/bin/bash
# GPU0 E2预备（captain批准选项②）：random_chronos2 PCA-32 共享缓存（E2 B1随机骨干臂必需，E0不产生）
# 无写冲突：E0/GPU1/GPU2 只写 cache/{fam}/chronos2；本任务只写 cache/{fam}/random_chronos2。
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/e0_baselines/markers
LOG=$OUT/logs_e0
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
echo "[gpu0e2prep] start $(date)"
for fam in DS02 DS04 HPC HPTLPT; do
  $PY scripts/e0_pca_warm.py "$fam" random_chronos2 > "$LOG/pca_warm_${fam}_random.log" 2>&1
  rc=$?
  echo "[gpu0e2prep] $fam random_chronos2 exit=$rc $(date)"
  if [ $rc -ne 0 ]; then echo "[gpu0e2prep] FAILED $fam"; exit 1; fi
done
touch "$MK/e2prep_random_cache.done"
echo "[gpu0e2prep] done $(date)"
