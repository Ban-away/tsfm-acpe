#!/bin/bash
# T19首种子42四卡（用户批准协议a下采样）：5变体×2臂=10run分布4卡，硬门控仅42，
# 预冻结10tag清单→4卡并行(per-tag锁)→wait子进程退出→verify_first42真NPZ验收→AWAITING停止
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30
PY=/root/miniconda3/bin/python
mkdir -p "$OUT/logs" "$OUT/per_seed" "$OUT/configs" "$OUT/checkpoints" "$OUT/raw_scores"
export PYTHONPATH=/root/autodl-tmp/code/src
if [ -f "$OUT/AWAITING_CODEX_RELEASE" ]; then echo "已AWAITING，拒绝"; exit 0; fi
$PY - <<'EOF'
import json, time
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"
tags = [f"t19_{v}_{a}_s42" for v in ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"] for a in ["full", "no"]]
json.dump({"tags": tags, "seed": 42, "variants": ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"],
           "frozen_at": time.strftime("%F %T"), "items": {}},
          open(f"{OUT}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
print("manifest pre-frozen:", len(tags), "tags")
EOF
# 每GPU顺序队列（variant:arm），10run分布4卡；捕获每run退出码，失败传播（echo不吞码）
run_queue () {
  local gpu=$1; shift
  local qfail=0
  for va in "$@"; do
    v=${va%%:*}; a=${va##*:}
    $PY "$S/t19_runner.py" --variant "$v" --arm "$a" --seed 42 --gpu "$gpu" --out-dir "$OUT" > "$OUT/logs/gpu${gpu}_${v}_${a}.log" 2>&1
    local rc=$?
    echo "[gpu$gpu $v $a] exit=$rc $(date '+%F %T')" >> "$OUT/logs/queue.log"
    if [ "$rc" -ne 0 ]; then qfail=1; fi
  done
  return $qfail
}
run_queue 0 HPTLPT:full HPT:no LPCHPC:full &
q0=$!
run_queue 1 HPTLPT:no LPCHPC:no HPC:full &
q1=$!
run_queue 2 HPT:full HPC:no &
q2=$!
run_queue 3 ALL:full ALL:no &
q3=$!
echo "queue_pids=$q0,$q1,$q2,$q3" >> "$OUT/logs/first42.log"
wait $q0; r0=$?
wait $q1; r1=$?
wait $q2; r2=$?
wait $q3; r3=$?
echo "queue_exits=$r0,$r1,$r2,$r3 $(date '+%F %T')" >> "$OUT/logs/first42.log"
$PY "$S/verify_first42.py" "$OUT" >> "$OUT/logs/first42.log" 2>&1
vrc=$?
echo "verify_exit=$vrc $(date '+%F %T')" >> "$OUT/logs/first42.log"
exit $vrc
