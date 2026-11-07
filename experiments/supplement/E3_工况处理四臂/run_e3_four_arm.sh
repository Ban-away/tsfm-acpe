#!/bin/bash
# E3 四臂自动运行脚本 —— 依次运行 A/B/C/D 四臂
# 用法: bash run_e3_four_arm.sh [seed]
# 默认 seed=42，可传 123 或 456

SEED=${1:-42}
PY=/root/miniconda3/bin/python
SCRIPT=/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py
LOGDIR=/root/autodl-tmp/logs_results/E3_工况处理四臂

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

for ARM in A B C D; do
    echo "============================================================"
    echo "[$(date)] E3 Arm $ARM seed=$SEED"
    echo "============================================================"
    $PY $SCRIPT --arm $ARM --seed $SEED 2>&1 | tee $LOGDIR/e3_arm${ARM}_seed${SEED}.log
    echo "[$(date)] Arm $ARM done"
    echo ""
done

echo "============================================================"
echo "[$(date)] E3 四臂全部完成 (seed=$SEED)"
echo "============================================================"
echo "结果文件:"
ls -la $LOGDIR/e3_*_seed${SEED}.json 2>/dev/null
echo ""
echo "汇总:"
for ARM in A B C D; do
    $PY -c "
import json
fp='$LOGDIR/e3_{'A':'A_none','B':'B_corrected','C':'C_binmean','D':'D_film'}['$ARM']_seed${SEED}.json'
d=json.load(open(fp))
m=d['best_metrics_5']
print(f'  Arm $ARM: 综合5={m[\"composite_5\"]:.4f} F1={m[\"f1\"]:.4f} AUC_l={m[\"auc_late\"]:.4f} FPR={m[\"fpr\"]:.4f} VUS-PR={d.get(\"vus_pr\",\"?\")}')
" 2>/dev/null
done
