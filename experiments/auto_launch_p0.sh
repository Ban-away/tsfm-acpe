#!/bin/bash
# 自动等待消融完成，然后启动3个P0实验
# GPU0: freeze       — eval模式（标准迁移学习）
# GPU1: freeze_train — train模式（控制变量，dropout激活）
# GPU2: random_init  — 随机初始化

RES=/root/autodl-tmp/pilot/repo/runs/full_validation
LOG=/tmp/p0_gap_launch.log

echo "[$(date)] P0启动器: 等待消融完成..." > $LOG

while true; do
    done0=$(grep -c "全部消融实验完成" /tmp/ablation_v3_gpu0.log 2>/dev/null)
    done1=$(grep -c "全部消融实验完成" /tmp/ablation_v3_gpu1.log 2>/dev/null)
    done2=$(grep -c "全部消融实验完成" /tmp/ablation_v3_gpu2.log 2>/dev/null)

    if [ "$done0" -ge 1 ] && [ "$done1" -ge 1 ] && [ "$done2" -ge 1 ]; then
        echo "[$(date)] 消融全部完成！启动P0实验" >> $LOG
        break
    fi

    n_results=0
    for f in ablation_unified_v3_gpu0.json ablation_unified_v3_gpu1.json ablation_unified_v3_gpu2.json; do
        if [ -f "$RES/$f" ]; then
            n_keys=$(/root/miniconda3/bin/python -c "import json; print(len(json.load(open('$RES/$f'))))" 2>/dev/null || echo 0)
            n_results=$((n_results + n_keys))
        fi
    done

    if [ "$n_results" -ge 5 ]; then
        echo "[$(date)] 消融结果确认5个配置完成！启动P0" >> $LOG
        break
    fi

    sleep 30
done

sleep 10

# GPU0: freeze (eval模式)
echo "[$(date)] 启动freeze (GPU0, eval模式)" >> $LOG
setsid bash -c 'CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/pilot/repo/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/p0_gap_experiment.py --gpu 0 --exp freeze > /tmp/p0_freeze.log 2>&1' &

# GPU1: freeze_train (train模式)
echo "[$(date)] 启动freeze_train (GPU1, train模式)" >> $LOG
setsid bash -c 'CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/pilot/repo/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/p0_gap_experiment.py --gpu 1 --exp freeze_train > /tmp/p0_freeze_train.log 2>&1' &

# GPU2: random_init
echo "[$(date)] 启动random_init (GPU2)" >> $LOG
setsid bash -c 'CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/pilot/repo/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/p0_gap_experiment.py --gpu 2 --exp random_init > /tmp/p0_random_init.log 2>&1' &

echo "[$(date)] P0实验已启动(3个)，预计25分钟完成" >> $LOG
