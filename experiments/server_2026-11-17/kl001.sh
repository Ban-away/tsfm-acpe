#!/bin/bash
LOG=/root/autodl-tmp/kl001.log
echo "=== KL 0.001 independent: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export CUDA_VISIBLE_DEVICES=2
PY=/root/miniconda3/bin/python
while pgrep -f "cnn_ae_fair.py" > /dev/null; do sleep 60; done
$PY -c "
import sys, json
src = open('/root/autodl-tmp/kl_sensitivity.py').read()
src = src.replace('for beta_val in [0.0001, 0.01]:', 'for beta_val in [0.001]:')
src = src.replace('with open(\"%s/kl_sensitivity.json\"%OUT,\"w\")', 'with open(\"%s/kl_sensitivity_001.json\"%OUT,\"w\")')
exec(compile(src, 'kl_sensitivity_001.py', 'exec'))
" > /root/autodl-tmp/logs_results/kl_sensitivity_001.log 2>&1
echo "=== KL 0.001 DONE: $(date) ===" >> $LOG
