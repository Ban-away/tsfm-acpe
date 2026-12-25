#!/bin/bash
# Stage1 E1 GPU1：方案A物理注意力全因子消融（7臂×4集×3种子）
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/markers_stage1
LOG=$OUT/logs_stage1
mkdir -p "$MK" "$LOG"
lock="$MK/gpu1.e1.claim"
if ! ( set -o noclobber; echo "$$" > "$lock" ) 2>/dev/null; then echo "[e1] already claimed"; exit 0; fi
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
echo "[e1] start $(date)"
$PY scripts/03_run_e1_attention_physics.py --datasets DS02 DS04 HPC HPTLPT --out-root "$OUT" --models-root /root/autodl-tmp/models --seeds 42 123 789 > "$LOG/e1_gpu1.log" 2>&1
rc=$?
echo "[e1] exit=$rc $(date)"
echo "$rc" > "$MK/e1.exitcode"
touch "$MK/e1.done"
