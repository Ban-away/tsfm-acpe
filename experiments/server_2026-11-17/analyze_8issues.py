# -*- coding: utf-8 -*-
import sys, io, json, os, glob, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

# 1. E3 raw_scores检查
log("=== E3 raw_scores ===")
e3_dir = glob.glob("/root/autodl-tmp/logs_results/E3_*/")[0]
npz = np.load(os.path.join(e3_dir, "raw_scores_D_film_seed42.npz"))
log(f"keys: {list(npz.keys())}")
for k in npz.keys():
    arr = npz[k]
    log(f"  {k}: shape={arr.shape}, dtype={arr.dtype}")
    if arr.ndim == 1 and len(arr) > 10:
        log(f"    min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f}")

# 2. C-MAPSS FD001检测延迟可行性
log("\n=== C-MAPSS FD001 ===")
import pandas as pd
data = []
with open('/root/autodl-tmp/data/C-MAPSS/train_FD001.txt') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            data.append([int(parts[0]), int(parts[1])] + [float(x) for x in parts[5:26]])
df = pd.DataFrame(data, columns=['eng', 'cycle'] + ['s%d' % i for i in range(21)])
log(f"FD001: {df['eng'].nunique()} engines")
for eng in sorted(df['eng'].unique())[:5]:
    ud = df[df['eng'] == eng]
    n = len(ud)
    log(f"  Engine {eng}: {n} cycles, dep_start={int(n*0.7)}")

# 3. Zenodo状态
log("\n=== Zenodo ===")
for f in sorted(glob.glob("/root/autodl-tmp/logs_results/opt_zenodo_W15*.json")):
    r = json.load(open(f))
    log(f"  {os.path.basename(f)}: score={r.get('score','N/A')}, seed={r.get('seed','?')}")

# 4. 全部JSON
total = len(glob.glob("/root/autodl-tmp/logs_results/**/*.json", recursive=True))
log(f"\nTotal JSON: {total}")

log("\nDONE")
