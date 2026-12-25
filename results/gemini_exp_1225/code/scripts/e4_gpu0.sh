#!/bin/bash
# Stage1 E4 GPU0：异方差+因果趋势+去混淆正则（4变体×4集×3种子）
# 依赖：GPU0 random缓存预备完成后接手（同一卡顺序互斥）
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/markers_stage1
LOG=$OUT/logs_stage1
mkdir -p "$MK" "$LOG"
lock="$MK/gpu0.e4.claim"
if ! ( set -o noclobber; echo "$$" > "$lock" ) 2>/dev/null; then echo "[e4] already claimed"; exit 0; fi
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
t=0
while [ ! -f "$OUT/e0_baselines/markers/e2prep_random_cache.done" ]; do
  sleep 30; t=$((t+30))
  if [ $t -ge 10800 ]; then echo "[e4] TIMEOUT waiting random cache prep"; exit 1; fi
done
echo "[e4] start $(date)"
$PY scripts/06_run_e4_hetero_and_trend.py --datasets DS02 DS04 HPC HPTLPT --out-root "$OUT" --models-root /root/autodl-tmp/models --backbone chronos2 --seeds 42 123 789 > "$LOG/e4_gpu0.log" 2>&1
rc=$?
echo "[e4] exit=$rc $(date)"
echo "$rc" > "$MK/e4.exitcode"
touch "$MK/e4.done"
