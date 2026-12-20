import json, glob, os
RES = "/root/autodl-tmp/code/runs/full_validation"
rows = []
for f in sorted(glob.glob(RES + "/p0_unified_*.json")):
    tag = os.path.basename(f)[len("p0_unified_"):-5]
    if tag.startswith("smoke"):
        continue
    try:
        d = json.load(open(f))
        res = d if "all_scores" in d else list(d.values())[0]
        m = res.get("all_scores", {}).get("max_P99", {})
        p5 = m.get("paper5")
        if p5 is None:
            p5 = (m["f1"] + m["pr_auc"] + m["auc_late"] + m["prec"] + (1 - m["fpr"])) / 5
        cfg = res.get("config", {})
        rows.append((tag, round(p5, 4), round(m["auc_late"], 4), cfg.get("train_windows"), cfg.get("LR_ENC")))
    except Exception as e:
        rows.append((tag, "ERR", str(e), "", ""))
for r in rows:
    print(r)
print("=== DIVERGED ===")
for f in sorted(glob.glob(RES + "/p0_unified_*.diverged")):
    print(os.path.basename(f)[len("p0_unified_"):-len(".json.diverged")], "|", open(f).read().strip())
