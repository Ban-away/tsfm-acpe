# -*- coding: utf-8 -*-
import re
O = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
for f in ["gpu2_hptlpt_full.log", "gpu3_hptlpt_no.log"]:
    txt = open(f"{O}/logs/{f}", encoding="utf-8", errors="replace").read()
    print(f"=== {f} ===")
    for line in txt.split("\n"):
        if "KEY_CHECK" in line or "train_win=" in line or "strict-stats" in line or "Ep" in line:
            print(" ", line[:160])
