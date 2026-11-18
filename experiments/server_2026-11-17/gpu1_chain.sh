#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=1
P=/root/miniconda3/bin/python
$P fd004_attribution.py --seed 42 > logs_results/w2_fd004_s42.log 2>&1
$P fd004_attribution.py --seed 789 > logs_results/w2_fd004_s789.log 2>&1
$P delay_fpr_curve.py > logs_results/w4_delay_fpr.log 2>&1
$P "code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py" --arm C --seed 789 > logs_results/w5_e3C_s789.log 2>&1
$P "code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py" --arm C --seed 2024 > logs_results/w5_e3C_s2024.log 2>&1
for m in raw sigma3 quantile; do
  $P e1_chronos.py --clean_mode $m --seed 456 > logs_results/e1_chronos_${m}_s456.log 2>&1
done
echo done > logs_results/gpu1_chain_done.txt
