#!/bin/bash
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2
PY=/root/miniconda3/bin/python
$PY /root/autodl-tmp/clean_runner.py --dataset hai_2007 --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/clean_hai2007_s42.log 2>&1
$PY /root/autodl-tmp/clean_runner.py --dataset zenodo_t1 --W 30 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/clean_zt1_s456.log 2>&1
echo DONE > /root/autodl-tmp/clean_gpu2b.done
