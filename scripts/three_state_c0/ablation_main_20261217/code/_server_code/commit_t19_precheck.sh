#!/bin/bash
cd /root/autodl-tmp/code || exit 1
cp /root/autodl-tmp/_sec_put/t19_precheck.py scripts/three_state_c0/ 2>/dev/null
git add scripts/three_state_c0/t19_precheck.py runs/ablation_main_20261217/t19_precheck.json
git commit -m 'T19§8.1五变体预检PASS: 传感14ch+W与DS02一致,42dev/18test,Fc三类,无W31W32,hs onset可定位'
git rev-parse HEAD
/root/miniconda3/bin/python - <<'EOF'
import json
d = json.load(open("runs/ablation_main_20261217/t19_precheck.json"))
print("A_var:", d["HPTLPT"]["A_var"])
print("units_fields:", d["HPTLPT"]["units_fields"])
print("T_var:", d["HPTLPT"]["T_var"])
EOF
