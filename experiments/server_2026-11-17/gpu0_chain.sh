#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
P=/root/miniconda3/bin/python
$P cnn_ae_fair_rerun.py > logs_results/w1_fair_rerun.log 2>&1
$P deep_baselines_fair.py --arch mlp_ae > logs_results/w3a_mlp.log 2>&1
$P deep_baselines_fair.py --arch lstm_ae > logs_results/w3b_lstm.log 2>&1
for m in raw sigma3 quantile; do
  $P e1_chronos.py --clean_mode $m --seed 123 > logs_results/e1_chronos_${m}_s123.log 2>&1
done
echo done > logs_results/gpu0_chain_done.txt
