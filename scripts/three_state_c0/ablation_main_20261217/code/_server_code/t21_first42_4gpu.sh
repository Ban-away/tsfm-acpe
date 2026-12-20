#!/bin/bash
# T21首种子42四卡并行（用户批准）：GPU0=DS04 full/GPU1=DS04 no/GPU2=DS07 full/GPU3=DS07 no
# 预冻结4tag清单→4实例(--no-manifest-reset原子锁更新)→等待全终态→verify_first42写AWAITING停止
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1
PY=/root/miniconda3/bin/python
mkdir -p "$OUT/logs" "$OUT/per_seed" "$OUT/configs"
export PYTHONPATH=/root/autodl-tmp/code/src
$PY - <<'EOF'
import json, time
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1"
tags = [f"t21_{ds}_{arm}_s42" for ds in ["DS04", "DS07"] for arm in ["full", "no"]]
json.dump({"tags": tags, "seed": 42, "datasets": ["DS04", "DS07"],
           "frozen_at": time.strftime("%F %T"), "items": {}},
          open(f"{OUT}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
print("manifest pre-frozen:", tags)
EOF
$PY "$S/t21_runner.py" --seed 42 --datasets DS04 --arm full --gpu 0 --no-manifest-reset --out-dir "$OUT" > "$OUT/logs/gpu0.log" 2>&1 &
p0=$!
$PY "$S/t21_runner.py" --seed 42 --datasets DS04 --arm no --gpu 1 --no-manifest-reset --out-dir "$OUT" > "$OUT/logs/gpu1.log" 2>&1 &
p1=$!
$PY "$S/t21_runner.py" --seed 42 --datasets DS07 --arm full --gpu 2 --no-manifest-reset --out-dir "$OUT" > "$OUT/logs/gpu2.log" 2>&1 &
p2=$!
$PY "$S/t21_runner.py" --seed 42 --datasets DS07 --arm no --gpu 3 --no-manifest-reset --out-dir "$OUT" > "$OUT/logs/gpu3.log" 2>&1 &
p3=$!
echo "pids=$p0,$p1,$p2,$p3" >> "$OUT/logs/first42.log"
# 等待子进程实际退出（非仅轮询文件），防早于清单更新
wait $p0; r0=$?
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
echo "runner_exits=$r0,$r1,$r2,$r3 $(date '+%F %T')" >> "$OUT/logs/first42.log"
$PY "$S/verify_first42.py" "$OUT" >> "$OUT/logs/first42.log" 2>&1
vrc=$?
echo "verify_exit=$vrc $(date '+%F %T')" >> "$OUT/logs/first42.log"
exit $vrc   # 传播验收失败码，末echo不吞码
