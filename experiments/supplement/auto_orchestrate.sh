#!/bin/bash
# E3→E4→E2 自动编排脚本（服务器端持续运行）
# 监控E3完成状态，自动触发后续任务
# 用法: nohup bash auto_orchestrate.sh > /root/autodl-tmp/logs_results/orchestrator.log 2>&1 &

LOGDIR="/root/autodl-tmp/logs_results"
E3_DIR="$LOGDIR/E3_工况处理四臂"
E4_DIR="$LOGDIR/E4_基线重置注入"
E2_DIR="$LOGDIR/E2_跨失效模式迁移"
PY=/root/miniconda3/bin/python
E3_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py"
E4_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E4_基线重置注入/e4_baseline_reset.py"
E2_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/e2_transfer.py"
PLOT_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/e3_plot_results.py"

export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

count_e3_results() {
    ls $E3_DIR/e3_*_seed*.json 2>/dev/null | wc -l
}

check_e3_arm_done() {
    local arm=$1 seed=$2
    local name=""
    case $arm in
        A) name="A_none";;
        B) name="B_corrected";;
        C) name="C_binmean";;
        D) name="D_film";;
    esac
    [ -f "$E3_DIR/e3_${name}_seed${seed}.json" ]
}

echo "[$(date)] Auto-orchestrator started"
echo "[$(date)] Waiting for E3 experiments to complete..."
echo "[$(date)] E3 GPU0: Arm A→B (seeds 42/123/456)"
echo "[$(date)] E3 GPU1: Arm C→D (seeds 42/123/456)"
echo ""

# === 阶段1: 等待E3 Arm D seed42完成 → 触发E4 ===
echo "[$(date)] Phase 1: Waiting for E3 Arm D seed42 (for E4)..."
while true; do
    if check_e3_arm_done D 42; then
        echo "[$(date)] E3 Arm D seed42 completed! Starting E4..."
        sleep 5  # 等文件写入完成
        CUDA_VISIBLE_DEVICES=0 $PY "$E4_SCRIPT" > "$E4_DIR/e4_run.log" 2>&1
        echo "[$(date)] E4 completed!"
        break
    fi
    n=$(count_e3_results)
    echo "[$(date)] E3 progress: $n/12 results"
    sleep 120
done

# === 阶段2: 等待E3全部完成 → 绘图 + 提交gitee ===
echo ""
echo "[$(date)] Phase 2: Waiting for all E3 to complete..."
while true; do
    n=$(count_e3_results)
    if [ "$n" -ge 12 ]; then
        echo "[$(date)] All 12 E3 results completed! Generating plots..."
        $PY "$PLOT_SCRIPT" > "$E3_DIR/plot_generation.log" 2>&1
        echo "[$(date)] Plots generated!"

        # 提交gitee
        cd /root/autodl-tmp/code
        git add -A
        git commit -m "experiments: E3四臂全部完成(12/12)+E4完成+绘图完成" 2>/dev/null
        git push origin experiment-minimal-verify 2>/dev/null
        git push origin experiment-minimal-verify:main 2>/dev/null
        echo "[$(date)] Synced to gitee!"
        break
    fi
    echo "[$(date)] E3 progress: $n/12 results"
    sleep 120
done

# === 阶段3: 启动E2（双卡并行）===
echo ""
echo "[$(date)] Phase 3: Starting E2 transfer matrix (dual GPU)..."
E2_GPU0="/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/gpu0_e2.sh"
E2_GPU1="/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/gpu1_e2.sh"

nohup bash "$E2_GPU0" > "$E2_DIR/gpu0_orchestrator.log" 2>&1 &
GPU0_PID=$!
echo "[$(date)] E2 GPU0 started (PID $GPU0_PID): DS01/03/05/07 → DS02"

sleep 5

nohup bash "$E2_GPU1" > "$E2_DIR/gpu1_orchestrator.log" 2>&1 &
GPU1_PID=$!
echo "[$(date)] E2 GPU1 started (PID $GPU1_PID): DS04/06/08a/08c → DS02"

# === 阶段4: 等待E2完成 ===
echo ""
echo "[$(date)] Phase 4: Waiting for E2 to complete..."
E2_TOTAL=24  # 8 subsets × 3 seeds
while true; do
    n=$(ls $E2_DIR/e2_*_to_DS02_seed*.json 2>/dev/null | wc -l)
    echo "[$(date)] E2 progress: $n/$E2_TOTAL results"
    if [ "$n" -ge "$E2_TOTAL" ]; then
        echo "[$(date)] E2 all complete!"
        cd /root/autodl-tmp/code
        git add -A
        git commit -m "experiments: E2迁移矩阵9×1切片全部完成(24/24)" 2>/dev/null
        git push origin experiment-minimal-verify 2>/dev/null
        git push origin experiment-minimal-verify:main 2>/dev/null
        echo "[$(date)] E2 synced to gitee!"
        break
    fi
    sleep 300
done

echo ""
echo "[$(date)] === ALL EXPERIMENTS COMPLETE ==="
echo "[$(date)] E3: 12/12, E4: done, E2: 24/24"
echo "[$(date)] Results in: $LOGDIR"
