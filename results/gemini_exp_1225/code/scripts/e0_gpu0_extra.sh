#!/bin/bash
# GPU0 追加：c2 HPC 完成后预热 HPC chronos2 PCA-32 共享缓存（E0 full-zero 输入；E1/E2/E4 复用）
# 不与 GPU1/GPU2 竞争：HPTLPT 缓存由 GPU1 的 E0 自行计算；HPC 缓存远早于 GPU2 的 E0 HPC 启动。
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/e0_baselines/markers
LOG=$OUT/logs_e0
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
t=0
while [ ! -f "$MK/c2_HPC.done" ]; do
  sleep 20; t=$((t+20))
  if [ $t -ge 7200 ]; then echo "[gpu0extra] TIMEOUT waiting c2_HPC.done"; exit 1; fi
done
echo "[gpu0extra] PCA warm HPC start $(date)"
$PY scripts/e0_pca_warm.py HPC > "$LOG/pca_warm_hpc.log" 2>&1
rc=$?
echo "[gpu0extra] PCA warm HPC exit=$rc $(date)"
[ $rc -eq 0 ] && touch "$MK/pca_HPC.done"
