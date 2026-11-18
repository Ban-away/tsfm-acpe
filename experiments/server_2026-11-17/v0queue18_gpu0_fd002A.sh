#!/bin/bash
# v0queue18: FD002 A 臂补四种子（填补同协议缺失格），等 Q15 队列驱动退出后在 GPU0 启动
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ps -ef | grep -q '[v]0queue15_gpu0_fd00x'; do sleep 45; done
sleep 30
run() {
  echo "[$(date +%H:%M:%S)] start fd002 A s$1" >> logs_results/v0queue18.progress
  CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python fd00x_armed.py --dataset fd002 --arm A --seed $1 > logs_results/fd00xarmed_fd002_A_s$1.log 2>&1
  echo "[$(date +%H:%M:%S)] done fd002 A s$1 rc=$?" >> logs_results/v0queue18.progress
}
for s in 42 123 456 789; do run $s; done
echo QUEUE18_ALL_DONE >> logs_results/v0queue18.progress
