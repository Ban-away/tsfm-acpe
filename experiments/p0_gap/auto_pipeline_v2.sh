#!/bin/bash
# 自动衔接脚本V2：处理所有剩余实验
# 当前运行：GPU0=noFiLM  GPU1=restoreIN  GPU2=freeze
# 完成后：
#   GPU0: full → noRecon
#   GPU1: noVAE
#   GPU2: random_init → freeze_train

RES=/root/autodl-tmp/pilot/repo/runs/full_validation
LOG=/tmp/auto_pipeline_v2.log
SCRIPTS=/root/autodl-tmp

echo "[$(date)] Pipeline V2启动" > $LOG

ENV="CUDA_VISIBLE_DEVICES=__GPU__ PYTHONPATH=/root/autodl-tmp/pilot/repo/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1"

run_exp() {
    local gpu=$1
    local script=$2
    local args=$3
    local logfile=$4
    echo "[$(date)] GPU${gpu}: 启动 ${script} ${args}" >> $LOG
    CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=/root/autodl-tmp/pilot/repo/src \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    /root/miniconda3/bin/python ${SCRIPTS}/${script} ${args} > ${logfile} 2>&1
    echo "[$(date)] GPU${gpu}: 完成 ${script} ${args}" >> $LOG
}

# 等待当前实验完成
wait_log() {
    local logfile=$1
    local keyword="全部消融实验完成\|DONE"
    while true; do
        if grep -qE "$keyword" "$logfile" 2>/dev/null; then
            return 0
        fi
        sleep 30
    done
}

# GPU0: noFiLM完成后 → full → noRecon
(
    wait_log /tmp/ablation_v3_gpu0.log
    echo "[$(date)] GPU0: noFiLM完成，启动full" >> $LOG
    run_exp 0 ablation_unified_v2.py "--gpu 0 --ablations full" /tmp/ablation_v3_gpu0_full.log
    echo "[$(date)] GPU0: full完成，启动noRecon" >> $LOG
    run_exp 0 ablation_unified_v2.py "--gpu 0 --ablations noRecon" /tmp/ablation_v3_gpu0_norecon.log
    echo "[$(date)] GPU0: noRecon完成" >> $LOG
) &

# GPU1: restoreIN完成后 → noVAE
(
    wait_log /tmp/ablation_v3_gpu1.log
    echo "[$(date)] GPU1: restoreIN完成，启动noVAE" >> $LOG
    run_exp 1 ablation_unified_v2.py "--gpu 1 --ablations noVAE" /tmp/ablation_v3_gpu1_novae.log
    echo "[$(date)] GPU1: noVAE完成" >> $LOG
) &

# GPU2: freeze完成后 → random_init → freeze_train
(
    wait_log /tmp/p0_freeze.log
    echo "[$(date)] GPU2: freeze完成，启动random_init" >> $LOG
    run_exp 2 p0_gap_experiment.py "--gpu 2 --exp random_init" /tmp/p0_random_init.log
    echo "[$(date)] GPU2: random_init完成，启动freeze_train" >> $LOG
    run_exp 2 p0_gap_experiment.py "--gpu 2 --exp freeze_train" /tmp/p0_freeze_train.log
    echo "[$(date)] GPU2: freeze_train完成" >> $LOG
) &

echo "[$(date)] Pipeline V2已启动3个并行队列" >> $LOG
echo "[$(date)] GPU0: noFiLM→full→noRecon" >> $LOG
echo "[$(date)] GPU1: restoreIN→noVAE" >> $LOG
echo "[$(date)] GPU2: freeze→random_init→freeze_train" >> $LOG
