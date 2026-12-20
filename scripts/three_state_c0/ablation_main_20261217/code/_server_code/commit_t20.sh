#!/bin/bash
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T20_MUSE
echo "--- gpu3 log ---"; tail -3 "$O/logs/gpu3_s123.log"
echo "--- per_seed ---"; ls "$O/per_seed/"
echo "--- summary keys ---"; ls "$O/summary/"
echo "--- sim residual by workbook (s42) ---"
/root/miniconda3/bin/python - <<'EOF'
import json, glob, os
O = "/root/autodl-tmp/code/runs/ablation_main_20261217/T20_MUSE"
for f in sorted(glob.glob(f"{O}/per_seed/t20_*_s42.json")):
    d = json.load(open(f))
    if "workbook" in d:
        print(d["workbook"], "n=", d["n_points"], "by_load_mean=", {k: round(v["residual_mean"], 1) for k, v in d["by_load"].items()})
    elif "stability_segments" in d:
        print("real seg means:", [round(s["residual_mean"], 1) for s in d["stability_segments"]])
EOF
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t20_precheck.py scripts/three_state_c0/t20_score.py scripts/three_state_c0/launch_t20.sh runs/ablation_main_20261217/T20_MUSE runs/ablation_main_20261217/t20_precheck.json
git commit -m 'T20 MUSE冻结模型跨域物理响应: 5仿真稳态网格(7负荷×40退化)同负荷残差排序+真实时序稳定性(无起点只报漂移/波动)+通道物理对齐提案(T2→T24/T3→T30/T4→T48/P2→P2,10通道填健康基线,单位℃→°R/Kpa→psia)+GPU2/3双种子推理完成;跨域探针非独立盲测'
git rev-parse HEAD
