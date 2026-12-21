#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout
echo "=== HPTLPT_full.log ==="; tail -6 "$B/channel_recovery/HPTLPT_full.log"
echo "=== HPTLPT_no.log ==="; tail -3 "$B/channel_recovery/HPTLPT_no.log"
echo "=== ALL_full.log ==="; tail -3 "$B/channel_recovery/ALL_full.log"
echo "=== recovery py进程 ==="; ps aux | grep t19_channel_recovery.py | grep -v grep | awk '{print $2, $10, $13, $14, $15, $16}'
echo CHECK_LOG_DONE
