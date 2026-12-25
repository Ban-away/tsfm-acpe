#!/bin/bash
# Stage1 E2 GPU2：快慢LPV-SSM超网络旗舰（6臂×4集×3种子，backbone chronos2）
# 依赖：random_chronos2 PCA缓存（GPU0预备），等待marker避免写冲突
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/markers_stage1
LOG=$OUT/logs_stage1
mkdir -p "$MK" "$LOG"
lock="$MK/gpu2.e2.claim"
if ! ( set -o noclobber; echo "$$" > "$lock" ) 2>/dev/null; then echo "[e2] already claimed"; exit 0; fi
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
t=0
while [ ! -f "$OUT/e0_baselines/markers/e2prep_random_cache.done" ]; do
  sleep 30; t=$((t+30))
  if [ $t -ge 10800 ]; then echo "[e2] TIMEOUT waiting random cache prep"; exit 1; fi
done
echo "[e2] start $(date)"
$PY scripts/04_run_e2_slow_fast_ssm.py --datasets DS02 DS04 HPC HPTLPT --out-root "$OUT" --models-root /root/autodl-tmp/models --backbone chronos2 --seeds 42 123 789 > "$LOG/e2_gpu2.log" 2>&1
rc=$?
echo "[e2] exit=$rc $(date)"
echo "$rc" > "$MK/e2.exitcode"
touch "$MK/e2.done"
