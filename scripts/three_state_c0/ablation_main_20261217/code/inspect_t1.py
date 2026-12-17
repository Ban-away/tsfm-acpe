# -*- coding: utf-8 -*-
"""t1 inspection: restoreIN archive, git diffs, model sizes."""
import json, os, glob, subprocess
import numpy as np

RES = "/root/autodl-tmp/code/runs/full_validation"

print("=== restoreIN files ===")
cands = sorted(glob.glob(RES + "/ablation_unified_v3_gpurIN*") + [RES + "/ablation_unified_v3_gpu1.json"])
for f in cands:
    print(os.path.basename(f), os.path.getsize(f))

print("\n=== per-file summary ===")
rows = []
for f in cands:
    if not f.endswith(".json"):
        continue
    d = json.load(open(f))
    for exp, r in d.items():
        cfg = r.get("config", {})
        asr = r.get("all_score_results", {})
        k = "max_P99" if "max_P99" in asr else None
        m = asr.get(k, {}) if k else r.get("best_metrics", {})
        rows.append(dict(file=os.path.basename(f), exp=exp, seed=cfg.get("seed"),
                         ep=cfg.get("EP"), W=cfg.get("W"), STR=cfg.get("STR"),
                         head_clip=cfg.get("head_clip"),
                         restore_in=cfg.get("restore_in", cfg.get("restoreIN", "??")),
                         cfg_keys=sorted(cfg.keys()),
                         combo=k, auc_late=m.get("auc_late"), pr_auc=m.get("pr_auc"),
                         score_keys=sorted(asr.keys())[:6]))
for r in rows:
    print(json.dumps(r, ensure_ascii=False))

print("\n=== npz availability ===")
for f in sorted(glob.glob(RES + "/ablation_unified_v3_gpurIN*.npz") + glob.glob(RES + "/ablation_unified_v3_gpu1.npz")):
    z = np.load(f)
    print(os.path.basename(f), {k: z[k].shape for k in z.files})

print("\n=== git diff stat (tracked modifications) ===")
os.chdir("/root/autodl-tmp/code")
print(subprocess.run(["git", "diff", "--stat"], capture_output=True, text=True).stdout)
print(subprocess.run(["git", "diff", "scripts/three_state_c0/p0_fdi.py"], capture_output=True, text=True).stdout[:3000])
print(subprocess.run(["git", "diff", "scripts/three_state_c0/p0_skab.py"], capture_output=True, text=True).stdout[:3000])

print("\n=== untracked counts ===")
st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
unt = [l for l in st.splitlines() if l.startswith("??")]
print("untracked:", len(unt))
for l in unt[:10]:
    print(l)

print("\n=== model size ===")
for root, dirs, files in os.walk("/root/autodl-tmp/models/amazon/chronos-2"):
    for fn in files:
        p = os.path.join(root, fn)
        print(p, os.path.getsize(p))

print("\n=== python/torch ===")
import torch, sys
print(sys.version)
print("torch", torch.__version__, "cuda", torch.version.cuda)
