#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
P=/root/miniconda3/bin/python
$P f2c_g_arms.py --dataset fd002 --arm G1_mean --seed 42 > logs_results/f2c_G1_mean_fd002_s42.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G1_mean --seed 123 > logs_results/f2c_G1_mean_fd002_s123.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G1_mean --seed 456 > logs_results/f2c_G1_mean_fd002_s456.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G1_mean --seed 789 > logs_results/f2c_G1_mean_fd002_s789.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G1_mean --seed 2024 > logs_results/f2c_G1_mean_fd002_s2024.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G2_mode --seed 42 > logs_results/f2c_G2_mode_fd002_s42.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G2_mode --seed 123 > logs_results/f2c_G2_mode_fd002_s123.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G2_mode --seed 456 > logs_results/f2c_G2_mode_fd002_s456.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G2_mode --seed 789 > logs_results/f2c_G2_mode_fd002_s789.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G2_mode --seed 2024 > logs_results/f2c_G2_mode_fd002_s2024.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G3_token --seed 42 > logs_results/f2c_G3_token_fd002_s42.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G3_token --seed 123 > logs_results/f2c_G3_token_fd002_s123.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G3_token --seed 456 > logs_results/f2c_G3_token_fd002_s456.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G3_token --seed 789 > logs_results/f2c_G3_token_fd002_s789.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G3_token --seed 2024 > logs_results/f2c_G3_token_fd002_s2024.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G4_2seg --seed 42 > logs_results/f2c_G4_2seg_fd002_s42.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G4_2seg --seed 123 > logs_results/f2c_G4_2seg_fd002_s123.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G4_2seg --seed 456 > logs_results/f2c_G4_2seg_fd002_s456.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G4_2seg --seed 789 > logs_results/f2c_G4_2seg_fd002_s789.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G4_2seg --seed 2024 > logs_results/f2c_G4_2seg_fd002_s2024.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G5_freq --seed 42 > logs_results/f2c_G5_freq_fd002_s42.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G5_freq --seed 123 > logs_results/f2c_G5_freq_fd002_s123.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G5_freq --seed 456 > logs_results/f2c_G5_freq_fd002_s456.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G5_freq --seed 789 > logs_results/f2c_G5_freq_fd002_s789.log 2>&1
$P f2c_g_arms.py --dataset fd002 --arm G5_freq --seed 2024 > logs_results/f2c_G5_freq_fd002_s2024.log 2>&1
echo done > logs_results/gpu0_f2c_done.txt
