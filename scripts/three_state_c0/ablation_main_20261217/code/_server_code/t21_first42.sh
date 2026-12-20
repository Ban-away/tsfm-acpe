#!/bin/bash
# T21首种子硬门控（Codex修复②③）：t21_runner仅seed42→verify_first42全验通过才写AWAITING。
# 子进程非零→runner非零退出+FAILED，不写AWAITING。禁止自动其余种子/超时放行。
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1
PY=/root/miniconda3/bin/python
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
if [ -f "$OUT/AWAITING_CODEX_RELEASE" ]; then
  echo "已AWAITING_CODEX_RELEASE，拒绝启动（须Codex明确放行+captain reassign）" >> "$OUT/logs/gate.log"
  exit 0
fi
echo "[first42] runner start $(date '+%F %T')" >> "$OUT/logs/gate.log"
$PY "$S/t21_runner.py" --seed 42 --datasets DS04,DS07 --out-dir "$OUT" --gpu 0 > "$OUT/logs/first42.log" 2>&1
rc=$?
echo "[first42] runner exit=$rc $(date '+%F %T')" >> "$OUT/logs/gate.log"
if [ "$rc" -ne 0 ]; then
  echo "[first42] runner失败rc=$rc，不写AWAITING（须修复+重验）" >> "$OUT/logs/gate.log"
  exit "$rc"
fi
$PY "$S/verify_first42.py" "$OUT" >> "$OUT/logs/first42.log" 2>&1
vrc=$?
echo "[first42] verify exit=$vrc $(date '+%F %T')" >> "$OUT/logs/gate.log"
exit "$vrc"
