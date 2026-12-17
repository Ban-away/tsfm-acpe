# -*- coding: utf-8 -*-
"""t1 cleanup prep: check processes, dump rIN json structure, build tar.gz archives."""
import json, os, subprocess, hashlib, time

print("=== running python/train processes ===")
ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
for l in ps.splitlines():
    if ("python" in l or "torchrun" in l) and "prep_cleanup" not in l and "grep" not in l:
        print(l)

print("\n=== rIN s123 full structure ===")
d = json.load(open("/root/autodl-tmp/code/runs/full_validation/ablation_unified_v3_gpurIN_s123.json"))
def walk(o, prefix="", depth=0):
    if depth > 2:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)):
                print(prefix + k, type(v).__name__, len(v))
                walk(v, prefix + k + ".", depth + 1)
            else:
                print(prefix + k, "=", v)
walk(d)

print("\n=== gpu1.json restoreIN entry ===")
d2 = json.load(open("/root/autodl-tmp/code/runs/full_validation/ablation_unified_v3_gpu1.json"))
print(json.dumps(d2.get("restoreIN", {}), indent=1)[:2200])

print("\n=== build archives ===")
AR = "/root/autodl-tmp/_cleanup_archive_20261217"
os.makedirs(AR, exist_ok=True)
jobs = [
    ("dataset_ncmapss.tar.gz", "/root/autodl-tmp/code/sota", "dataset_ncmapss"),
    ("tranad_artifacts.tar.gz", "/root/autodl-tmp/code/sota/TranAD", "plots processed checkpoints"),
    ("gt_dynamic_logs.tar.gz", "/root/autodl-tmp/logs_results", "GT_dynamic GT_dynamic_h15 GT_dynamic_h30 GT_dynamic_h60 GT_dynamic_h120"),
    ("fdi_ds03_relation_logs.tar.gz", "/root/autodl-tmp/logs_results", "FDI_DS03_relation FDI_DS03_relation_truth_target FDI_DS03_relation_truth_hgb FDI_DS03_relation_enginecal"),
]
for name, base, items in jobs:
    out = os.path.join(AR, name)
    if os.path.exists(out):
        print("exists", out); continue
    t0 = time.time()
    r = subprocess.run(f"cd {base} && tar czf {out} {items}", shell=True, capture_output=True, text=True)
    print(name, "rc=", r.returncode, f"{time.time()-t0:.0f}s", r.stderr[:300])

print("\n=== md5 + sizes ===")
paths = [os.path.join(AR, fn) for fn in sorted(os.listdir(AR))]
paths.append("/root/autodl-tmp/results/aero_features.pt")  # download directly, no copy
for p in paths:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    print(os.path.basename(p), os.path.getsize(p), h.hexdigest())

print("\n=== TranAD provenance ===")
for repo in ["TranAD", "Anomaly-Transformer", "Time-Series-Library", "TimesNet"]:
    b = f"/root/autodl-tmp/code/sota/{repo}"
    url = subprocess.run(["git", "-C", b, "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(["git", "-C", b, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", b, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    print(repo, url, commit, "dirty" if dirty else "clean")

print("\n=== dataset_ncmapss regeneration source check ===")
r = subprocess.run("grep -rl 'dataset_ncmapss' /root/autodl-tmp/code/sota --include='*.py' | head", shell=True, capture_output=True, text=True)
print(r.stdout)
print("DONE")
