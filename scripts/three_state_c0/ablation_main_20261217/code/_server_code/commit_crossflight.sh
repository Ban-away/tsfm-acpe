#!/bin/bash
cd /root/autodl-tmp/code || exit 1
O=runs/ablation_main_20261217/T19_AGTF30
echo "--- T19 main JSON (exclude .p1a_eval) ---"
ok=0; fail=0
for f in $O/per_seed/*.json; do
  case "$f" in *.p1a_eval.json) continue;; *.FAILED.json) fail=$((fail+1));; *) ok=$((ok+1));; esac
done
echo "converged_main=$ok failed=$fail"
echo "--- training procs ---"
ps aux | grep t19_runner | grep -v grep | awk '{print $13, $14, $15, $16}'
echo "--- pending tags ---"
for v in HPTLPT HPT LPCHPC HPC ALL; do for a in full no; do
  t="t19_${v}_${a}_s42"
  if [ ! -f "$O/per_seed/$t.json" ] && [ ! -f "$O/per_seed/$t.FAILED.json" ]; then echo "pending $t"; fi
done; done
git add scripts/three_state_c0/crossflight_audit.py scripts/three_state_c0/noncrossflight_prep.py runs/ablation_main_20261217/crossflight_audit.json runs/ablation_main_20261217/noncrossflight_prep.json
git commit -m 'Codex10:52 CPU复核: 跨航班窗独立审计(DS04 train6/val0/test337,DS07 train6/val0/test336,T19下采样16/2142,核实Codex计数)+不跨航班准备修正样本数(DS04 test59704/DS07 test47492/DS02 test20699含195跨航班/T19 2126)+训练签名模板+T22官方test跨航班核查;现版历史口径保留不重训'
git rev-parse HEAD
