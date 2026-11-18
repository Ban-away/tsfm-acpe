#!/bin/bash
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=3
PY=/root/miniconda3/bin/python
$PY /root/autodl-tmp/clean_runner.py --dataset hai_2103 --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/clean_hai2103_s42.log 2>&1
$PY /root/autodl-tmp/clean_runner.py --dataset zenodo_t2 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/clean_zt2_s456.log 2>&1
$PY /root/autodl-tmp/clean_runner.py --dataset zenodo_t3 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/clean_zt3_s456.log 2>&1
echo DONE > /root/autodl-tmp/clean_gpu3b.done
