# -*- coding: utf-8 -*-
import json, glob, os, sys, io, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
E2_DIR = "/root/autodl-tmp/logs_results/E2_" + chr(0x8de8)+chr(0x5931)+chr(0x6548)+chr(0x6a21)+chr(0x5f0f)+chr(0x8fc1)+chr(0x79fb)
jsons = sorted(glob.glob(E2_DIR + "/e2_*_to_DS02_seed*.json"))
print(f"E2 results: {len(jsons)}")
sources = ["DS01","DS03","DS04","DS05","DS06","DS07","DS08a","DS08c"]
results = {}
for jf in jsons:
    fname = os.path.basename(jf)
    parts = fname.replace(".json","").split("_")
    source = parts[1]; seed = parts[-1].replace("seed","")
    r = json.load(open(jf))
    pr = r.get("pr_auc", 0); f1 = r.get("f1", 0); auc = r.get("auc_late", r.get("auc",0))
    results.setdefault(source, {})[seed] = {"pr_auc": pr, "f1": f1, "auc": auc}
    print(f"  {source} s{seed}: PR-AUC={pr:.4f} F1={f1:.4f}")
ds02_pr = 0.937
print(f"\nMigration loss (vs DS02={ds02_pr}):")
for src in sources:
    if src in results:
        vals = [v["pr_auc"] for v in results[src].values()]
        mean_pr = np.mean(vals); loss = ds02_pr - mean_pr
        print(f"  {src}: mean={mean_pr:.4f} loss={loss:.4f} {'PASS' if loss<=0.15 else 'FAIL'}")
n_pass = sum(1 for s in results if ds02_pr-np.mean([v["pr_auc"] for v in results[s].values()])<=0.15)
print(f"\nSummary: {n_pass}/{len(results)} sources pass")
with open("/root/autodl-tmp/logs_results/e2_analysis.json","w") as f:
    json.dump({"results":results,"n_pass":n_pass},f,indent=2,default=str)
print("Done.")
