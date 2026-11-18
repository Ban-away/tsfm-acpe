#!/bin/bash
# q23b：GPU1 等 E5 m2fix 退出后 → FD001/003 D 臂 + FDI D 臂
P=/root/miniconda3/bin/python
cd /root/autodl-tmp
while pgrep -f 'python e5_arms[.]py' > /dev/null; do sleep 30; done
echo "[$(date +%H:%M:%S)] e5 released, q23b start on GPU1" >> logs_results/q23.progress
LOG=fd00xarmed_fd001_D_s42.log; CUDA_VISIBLE_DEVICES=1 $P fd00x_armed.py --dataset fd001 --arm D --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd001_D (exit $?)" >> logs_results/q23.progress
LOG=fd00xarmed_fd003_D_s42.log; CUDA_VISIBLE_DEVICES=1 $P fd00x_armed.py --dataset fd003 --arm D --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd003_D (exit $?)" >> logs_results/q23.progress
LOG=fdiarmed_D_s42.log;         CUDA_VISIBLE_DEVICES=1 $P fdi_armed.py --arm D --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fdi_D (exit $?)" >> logs_results/q23.progress
echo "[$(date +%H:%M:%S)] q23b ALL DONE" >> logs_results/q23.progress
