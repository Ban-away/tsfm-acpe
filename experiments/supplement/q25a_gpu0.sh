#!/bin/bash
# q25a（GPU0）：等 q24a 退出 → FD004 D-shuf 对照 4 种子
# 目的：区分 FiLM 增益来自"条件信息"还是"隐式正则/种子稳定化"。
# 若 D-shuf ≈ D（0.82）→ 增益与条件信息无关（正则假说）；若 D-shuf ≈ A（0.72）→ 增益来自条件信息。
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/q25.progress
while pgrep -f 'q24a_gpu0[.]sh' > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] q24a released, q25a start on GPU0" >> $LOG
for s in 42 123 456 789; do
  L=logs_results/fd00xarmed_fd004_Dshuf_s${s}.log
  CUDA_VISIBLE_DEVICES=0 $P fd00x_shuf.py --dataset fd004 --arm Dshuf --seed $s >> $L 2>&1
  echo "[$(date +%H:%M:%S)] DONE fd004_Dshuf_s${s} (exit $?)" >> $LOG
done
echo "[$(date +%H:%M:%S)] q25a ALL DONE" >> $LOG
