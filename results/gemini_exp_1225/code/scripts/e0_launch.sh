#!/bin/bash
# E0 总发车：CPU 审计+泄漏演示制备 -> 审计全过才 3 卡并行（每卡一任务，.claim 互斥）
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/e0_baselines/markers
LOG=$OUT/logs_e0
mkdir -p "$MK" "$LOG"
cd "$CODE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "[launch] audit start $(date)"
$PY scripts/e0_audit_and_leakprep.py --datasets DS02 DS04 HPC HPTLPT --out-root "$OUT" > "$LOG/e0_audit.log" 2>&1
rc=$?
echo "[launch] audit exit=$rc $(date)"
if [ $rc -ne 0 ]; then echo "[launch] AUDIT FAILED - not dispatching GPUs"; exit 1; fi
for g in 0 1 2; do
  lock="$MK/gpu${g}.e0.claim"
  if ( set -o noclobber; echo "$$" > "$lock" ) 2>/dev/null; then
    nohup bash "$CODE/scripts/e0_gpu${g}.sh" > "$LOG/gpu${g}_driver.log" 2>&1 &
    echo "[launch] gpu$g PID=$!"
  else
    echo "[launch] gpu$g already claimed, skip"
  fi
done
echo "[launch] dispatched $(date)"
