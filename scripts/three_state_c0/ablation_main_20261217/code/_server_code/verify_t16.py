# -*- coding: utf-8 -*-
import json, os, glob
T = "/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched"
ps = glob.glob(f"{T}/per_seed/*.json")
ok = [f for f in ps if not f.endswith(".FAILED.json")]
fail = [f for f in ps if f.endswith(".FAILED.json")]
print("per_seed ok:", len(ok), "failed:", len(fail))
r = json.load(open(f"{T}/summary/trial_check_t16.json"))
print("trial_check all_ok:", all(v["all_ok"] for v in r.values()), "n=", len(r))
bad = {k: [c for c, v in vv["checks"].items() if not v] for k, vv in r.items() if not vv["all_ok"]}
print("trial_check fails:", bad)
s = json.load(open(f"{T}/summary/t16_summary.json"))
for G in ["INTERP", "EXTRAP"]:
    g = s["groups"][G]
    print(G, {a: (g["arms"][a]["n"], round(g["arms"][a]["region_composite5_mean"], 4)) for a in ["full", "nofilm"]})
    print("  attribution:", {a: round(g["g6_vs_matched_attribution"][a]["mean"], 4) if g["g6_vs_matched_attribution"][a]["mean"] is not None else None for a in ["full", "nofilm"]})
print("VERIFY_T16_DONE")
