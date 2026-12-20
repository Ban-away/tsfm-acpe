#!/bin/bash
pkill -f 't19_runner.py'
sleep 2
ps aux | grep t19_runner | grep -v grep | wc -l
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0
echo SMOKE_KILLED
