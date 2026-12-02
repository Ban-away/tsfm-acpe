#!/bin/bash
# 无残留续跑：杀残留进程→跳过已完成→3卡并行HAI+SOTA
cd /root/autodl-tmp/code
export PYTHONPATH=src
LOG=/root/autodl-tmp/logs_results
# 1. 杀残留python实验进程（保留SSH）
/root/miniconda3/bin/python /root/autodl-tmp/scripts/kill_batch.py 2>/dev/null
pkill -f "main.py --mode" 2>/dev/null
sleep 3
# 2. 检测GPU数
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "GPU数: $NGPU"
# 3. HAI任务（跳过已完成）
TASKS=/root/autodl-tmp/scripts/resume_hai_tasks.txt
> $TASKS
for ds in hai_2204 hai_2007 hai_2103; do for s in 42 123; do
  [ -f "$LOG/clean_${ds}_W60_EP300_full_s${s}.json" ] || echo "$ds $s" >> $TASKS
done; done
echo "HAI待跑: $(wc -l < $TASKS)"
RUN=/root/autodl-tmp/code/experiments/supplement/clean_runner_film.py
worker() { local gpu=$1; while true; do
  task=$(flock /root/autodl-tmp/scripts/resume.lock -c "head -1 $TASKS; sed -i '1d' $TASKS")
  [ -z "$task" ] && break
  ds=$(echo $task | awk '{print $1}'); s=$(echo $task | awk '{print $2}')
  CUDA_VISIBLE_DEVICES=$gpu /root/miniconda3/bin/python $RUN --dataset $ds --W 60 --EP 300 --BS 64 --agg max --pct 99 --seed $s > $LOG/film_${ds}_s${s}.log 2>&1
done; }
touch /root/autodl-tmp/scripts/resume.lock
for g in $(seq 0 $((NGPU-1))); do worker $g & done
wait
echo "RESUME_HAI_DONE"
