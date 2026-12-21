#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OD=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/p1a_cnnae.py" "$S/p0_ncm.py" && echo COMPILE_OK
# 补nc_DS02_full config test_windows（从per_seed权威值）
$PY - <<'EOF'
import json
OD = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
ps = json.load(open(f"{OD}/per_seed/nc_DS02_full_s42.json"))
cfgp = f"{OD}/configs/nc_DS02_full_s42.json"
cfg = json.load(open(cfgp))
cfg["test_windows"] = ps.get("test_windows")
json.dump(cfg, open(cfgp, "w"), indent=2, default=str)
print("patched nc_DS02_full config test_windows=", cfg["test_windows"])
EOF
# 清CNN-AE残留锁（KEY_CHECK_FAIL exit2前未建锁? p1a_cnnae无per-tag锁,保险）
export PYTHONPATH=/root/autodl-tmp/code/src
nohup $PY "$S/p1a_cnnae.py" --noncross-flight --key-check-tag nc_DS02_full_s42 --tag nc_DS02_cnnae_s42 --gpu 0 --seed 42 --out-dir "$OD" > "$OD/logs/gpu0_cnnae_retry.log" 2>&1 &
echo "cnnae_pid=$!"
sleep 40
echo "--- cnnae log ---"; tail -6 "$OD/logs/gpu0_cnnae_retry.log"
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo CNN-AE_RELAUNCHED
