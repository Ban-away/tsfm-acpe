#!/bin/bash
# T19/T21 首种子硬门控 v2（Codex硬约束+20:41修复）：仅seed42，原子互斥，查runner/输入，
# 失败非零退出+FAILED标志，成功验全产物后才写AWAITING_CODEX_RELEASE。禁止自动其余种子/自行/超时放行。
# 用法: tN_first42.sh  (脚本名决定task)
TASK=$(basename "$0" | grep -oE '^t[0-9]+')   # t19 或 t21
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
case "$TASK" in
  t19) OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30; RUNNER="$S/t19_runner.py";;
  t21) OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1; RUNNER="$S/t21_runner.py";;
  *) echo "bad task"; exit 2;;
esac
# 隔离测试可用env覆盖OUT/RUNNER（正式运行不设则用默认）
OUT=${FIRST42_OUT:-$OUT}
RUNNER=${FIRST42_RUNNER:-$RUNNER}
mkdir -p "$OUT/logs"
GLOG="$OUT/logs/gate.log"
export PYTHONPATH=/root/autodl-tmp/code/src
# 原子互斥：mkdir锁，防并发/重复
LOCK="$OUT/.first42.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "[gate] LOCK exists — another first42 running or stale, refuse duplicate $(date '+%F %T')" >> "$GLOG"; exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
# 已等待审核→拒绝任何种子
if [ -f "$OUT/AWAITING_CODEX_RELEASE" ]; then
  echo "[gate] AWAITING_CODEX_RELEASE exists — refuse any seed (须Codex放行+captain reassign) $(date '+%F %T')" >> "$GLOG"; exit 0
fi
# 已失败→拒绝自动重试（须人工/Codex介入）
if [ -f "$OUT/FIRST42_FAILED" ]; then
  echo "[gate] FIRST42_FAILED exists — refuse auto-retry $(date '+%F %T')" >> "$GLOG"; exit 1
fi
# 查runner存在
if [ ! -f "$RUNNER" ]; then
  echo "[gate] RUNNER MISSING $RUNNER — FAILED $(date '+%F %T')" >> "$GLOG"
  echo "runner_missing $RUNNER $(date '+%F %T')" > "$OUT/FIRST42_FAILED"; exit 1
fi
# 仅seed42，无其余种子循环
echo "[first42] start seed42 $(date '+%F %T')" >> "$GLOG"
"$PY" "$RUNNER" --seed 42 --out-dir "$OUT" > "$OUT/logs/first42.log" 2>&1
rc=$?
echo "[first42] runner exit=$rc $(date '+%F %T')" >> "$GLOG"
if [ "$rc" -ne 0 ]; then
  echo "[gate] runner exit $rc NONZERO — FAILED, no AWAITING $(date '+%F %T')" >> "$GLOG"
  echo "runner_exit_$rc $(date '+%F %T')" > "$OUT/FIRST42_FAILED"; exit "$rc"
fi
# 成功须验全产物：per_seed至少1个json+对应npz（runner首轮各子集seed42）
# 按首轮预定子集×模型清单逐项严格验收(同tag/seed42/版本分区/可读/非空/有限/无FAILED);分批先导仅验covered
if ! "$PY" "$S/verify_first42.py" "$OUT" >> "$GLOG" 2>&1; then
  echo "[gate] ARTIFACT VERIFY FAIL (逐项清单未过) — FAILED, no AWAITING $(date '+%F %T')" >> "$GLOG"
  echo "artifact_verify_fail $(date '+%F %T')" > "$OUT/FIRST42_FAILED"; exit 1
fi
# 清单逐项验收通过才写等待审核
echo "AWAITING_CODEX_RELEASE $(date '+%F %T') — 首轮seed42完成且清单逐项验收通过，停止；禁止自动其余种子/超时放行；须Codex核查通过+明确放行+captain reassign" > "$OUT/AWAITING_CODEX_RELEASE"
echo "[gate] AWAITING_CODEX_RELEASE written (artifacts verified), STOP. No auto continuation, no timeout release. $(date '+%F %T')" >> "$GLOG"
exit 0
