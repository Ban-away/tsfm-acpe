# -*- coding: utf-8 -*-
"""P0-A 服务器侧：独立v2标签计算+旧缓存登记+只读保护+新旧映射（不触碰G6运行中输入）。
- 不修改 /root/autodl-tmp/code/src 与任何运行中脚本；
- 旧缓存目录 labels_*.csv 内容不改，仅 chmod 444 只读保留；
- 新产物全部写入 /root/autodl-tmp/code/runs/cache_v2_p0a/。
"""
import os, sys, io, json, hashlib, glob, re, stat, time
import numpy as np, pandas as pd, h5py
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
OLD_DIRS = ["/root/autodl-tmp/code/runs/cache", "/root/autodl-tmp/pilot/repo/runs/cache"]
OUT = "/root/autodl-tmp/code/runs/cache_v2_p0a"
os.makedirs(OUT, exist_ok=True)
TRAIN = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
W = 60; STR = 60
LABEL_VERSION = "v2_hsrow_20261218"
rep = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "label_version": LABEL_VERSION}

def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

rep["h5_sha256"] = sha256(H5)
rep["h5_sha256_match_review"] = rep["h5_sha256"] == "47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765"

# ---- 旧缓存登记（内容快照） ----
old_cache = {}
for d in OLD_DIRS:
    entries = []
    for p in sorted(glob.glob(os.path.join(d, "labels_*.csv"))):
        df = pd.read_csv(p)
        entries.append({"file": p, "md5": md5(p), "mtime": time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(p))),
                        "rows": len(df), "columns": list(df.columns),
                        "DS02_t_s_row": {int(r.unit): int(r.t_s_row) for r in df.itertuples() if str(getattr(r, "unit", "")).isdigit()} if "t_s_row" in df.columns else None})
    old_cache[d] = entries
rep["old_cache_snapshot"] = old_cache

# ---- 独立v2标签（与修复后build_labels同算法，独立实现） ----
rows = []
with h5py.File(H5, "r") as f:
    for sp in ("dev", "test"):
        A, T = f[f"A_{sp}"][:], f[f"T_{sp}"][:]
        for u in pd.unique(A[:, 0]).astype(int):
            m = A[:, 0] == u
            idx = np.flatnonzero(m)
            assert idx[-1] - idx[0] + 1 == len(idx)
            Au, Tu = A[m], T[m]
            first_row = int(idx[0])
            cyc, hs = Au[:, 1].astype(int), Au[:, 3]
            n = len(cyc)
            zi = np.flatnonzero(hs == 0)
            start = int(zi[0]) if len(zi) else -1
            t_s_cycle = int(cyc[start]) if start >= 0 else -1
            tmin_c = pd.Series(Tu.min(axis=1)).groupby(cyc).mean()
            below = tmin_c.index[tmin_c.values < -0.005]
            rows.append(dict(unit=int(u), split=sp, t_s_cycle=t_s_cycle, t_s_official=t_s_cycle,
                             t_s_row=first_row + start if start >= 0 else -1, t_s_row_local=start,
                             t_s_cycle_true=t_s_cycle, eol_cycle=int(cyc.max()), eol_row=first_row + n - 1,
                             t_thr_cycle=int(below[0]) if len(below) else -1, n_rows=n,
                             all_healthy=len(zi) == 0, degraded_at_start=start == 0,
                             state_rollback=bool(np.any(np.diff(hs) > 0)),
                             within_cycle_flip=bool((pd.Series(hs).groupby(cyc).nunique() > 1).any()),
                             onset_at_cycle_boundary=bool(start > 0 and cyc[start] != cyc[start - 1]),
                             label_version=LABEL_VERSION,
                             deg_cols=json.dumps(sorted(set(np.where(Tu < -1e-6)[1].tolist())))))
new = pd.DataFrame(rows)
new.to_csv(os.path.join(OUT, "labels_DS02_v2_standalone.csv"), index=False)

# ---- 窗级验收（固定协议）+ 新旧映射 ----
maprows = []; relabel = []
with h5py.File(H5, "r") as f:
    A = {"dev": f["A_dev"][:], "test": f["A_test"][:]}
counts = {"train": 0, "val": 0, "test": 0, "y": 0, "late": 0, "old_y": 0, "old_late": 0}
per_unit = {}
for u in TRAIN + TEST:
    sp = "dev" if u in np.unique(A["dev"][:, 0]) else "test"
    m = A[sp][:, 0] == u
    Au = A[sp][m]
    cyc, hs = Au[:, 1].astype(int), Au[:, 3]
    n = len(cyc)
    r = new[new.unit == u].iloc[0]
    start = int(r.t_s_row_local)
    hs_c = pd.Series(hs).groupby(cyc).mean()
    pos = int(np.argmax(hs_c.values < 0.999))
    prev = int(np.argmax(cyc == pos))  # 旧bug行
    wt = np.arange(W - 1, n - 2, STR)
    if u in TRAIN:
        wt = wt[cyc[wt + 1] < 3]; nv = int(0.2 * len(wt))
    else:
        wt = wt[wt >= W]; nv = 0
    y = (wt + 1 >= start); late = 2 * (wt + 1) >= n + start
    old = (wt + 1 >= prev); old_late = 2 * (wt + 1) >= n + prev
    rl = int((old & ~y).sum())
    if u in TRAIN:
        counts["train"] += len(wt) - nv; counts["val"] += nv
    else:
        counts["test"] += len(wt); counts["y"] += int(y.sum()); counts["late"] += int(late.sum())
        counts["old_y"] += int(old.sum()); counts["old_late"] += int(old_late.sum())
        per_unit[u] = int(len(wt))
        for t in wt[old & ~y]:
            relabel.append([u, int(t), int(cyc[t])])
    maprows.append({"unit": u, "split": sp, "old_t_s_row_local": prev, "new_t_s_row_local": start,
                    "new_t_s_row_global": int(r.t_s_row), "true_onset_cycle": int(r.t_s_cycle_true),
                    "row_shift": start - prev, "windows": int(len(wt)), "val": nv, "relabel": rl})
pd.DataFrame(maprows).to_csv(os.path.join(OUT, "label_mapping_server.csv"), index=False)
pd.DataFrame(relabel, columns=["unit", "wt", "cycle"]).to_csv(os.path.join(OUT, "relabel_windows_server.csv"), index=False)
rep["counts"] = counts; rep["per_unit_test_windows"] = per_unit
rep["acceptance"] = {
    "train_1715": counts["train"] == 1715, "val_427": counts["val"] == 427,
    "test_33692": counts["test"] == 33692, "y_23257": counts["y"] == 23257, "late_11629": counts["late"] == 11629,
    "per_unit": per_unit == {11: 11057, 14: 2611, 15: 7223, 20: 12801},
    "relabel_444": len(relabel) == 444,
    "old_y_23701": counts["old_y"] == 23701, "old_late_11851": counts["old_late"] == 11851}

# ---- 与上传的v2缓存交叉核对 ----
v2files = glob.glob(os.path.join(OUT, "labels_DS02_v2_*.csv"))
v2files = [p for p in v2files if "standalone" not in p]
if v2files:
    up = pd.read_csv(v2files[0])
    mg = up.merge(new, on="unit", suffixes=("_up", "_srv"))
    same = all((mg[f"{c}_up"] == mg[f"{c}_srv"]).all() for c in ["t_s_row", "t_s_row_local", "t_s_cycle_true", "t_s_official"])
    rep["uploaded_v2_cache_match"] = bool(same)
    rep["uploaded_v2_file"] = os.path.basename(v2files[0])
else:
    rep["uploaded_v2_cache_match"] = None

# ---- 缓存读取者登记 ----
readers = []
roots = ["/root/autodl-tmp/code/scripts", "/root/autodl-tmp/code/experiments", "/root/autodl-tmp/scripts", "/root/autodl-tmp/code/src"]
for root in roots:
    for p in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        if "__pycache__" in p:
            continue
        try:
            txt = open(p, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        hits = re.findall(r'["\']([^"\']*runs/cache[^"\']*)["\']', txt)
        if hits:
            readers.append({"file": p, "cache_paths": sorted(set(hits)),
                            "uses_build_or_load": "build_or_load" in txt})
readers.sort(key=lambda r: r["file"])
json.dump(readers, open(os.path.join(OUT, "cache_readers_registration.json"), "w"), indent=1)
rep["n_cache_reader_files"] = len(readers)
rep["readers_by_dir"] = {}
for r in readers:
    for cp in r["cache_paths"]:
        key = "code/runs/cache" if "pilot" not in cp else "pilot/repo/runs/cache"
        rep["readers_by_dir"][key] = rep["readers_by_dir"].get(key, 0) + 1

# ---- 旧缓存只读保护（内容不变） ----
before = {p: md5(p) for d in OLD_DIRS for p in glob.glob(os.path.join(d, "labels_*.csv"))}
for p in before:
    os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
after = {p: md5(p) for p in before}
rep["old_cache_readonly_set"] = True
rep["old_cache_content_unchanged"] = before == after
rep["old_cache_files_protected"] = len(before)

json.dump(rep, open(os.path.join(OUT, "server_cache_report.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(rep, ensure_ascii=False, indent=1)[:3000])
print("SERVER P0-A DONE")