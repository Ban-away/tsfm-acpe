# -*- coding: utf-8 -*-
"""P0-A 独立验证：修复后标签 vs 复核目录 windows.csv 逐窗比对（本地，只读复核数据）。
验收：训练1715/验证427逐窗一致；测试全段23257/晚段11629；逐机组u11=11057/u14=2611/u15=7223/u20=12801；
旧算法复现old/old_late列（证明bug诊断）；444误标窗清单；G6区域新标签计数核对g6_label_check.csv。
"""
import sys, os, io, json, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\Development\paper\code\src")
import numpy as np, pandas as pd
from tsfm_acpe.data.ncmapss import NCMAPSSAdapter
from tsfm_acpe.data import labels as L

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\04_实验结果汇总\DS02_标签与基线复核_20261218"
G6 = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\G6_未见工况审计与划分_2026-12-17\audit_data"
H5 = r"D:\Development\paper\data\main\N-CMAPSS\data_set\N-CMAPSS_DS02-006.h5"
TRAIN = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
W = 60; STR = 60
rep = {}

# 0) 文件哈希
h = hashlib.sha256()
with open(H5, "rb") as f:
    for b in iter(lambda: f.read(1024 * 1024), b""):
        h.update(b)
meta = json.load(open(os.path.join(REF, "metadata.json"), encoding="utf-8"))
rep["h5_sha256"] = h.hexdigest()
rep["h5_sha256_match"] = h.hexdigest() == meta["ds02_sha256"]
assert rep["h5_sha256_match"], "h5 hash mismatch"

# 1) 修复后标签
ad = NCMAPSSAdapter({"data": {"path": H5, "dataset": "DS02",
                              "splits": {"train": TRAIN, "calib": [], "hold": [], "test": TEST}}})
df, chk = L.build_or_load(ad, os.path.join(BASE, "cache_v2"), window_len=W, stride=STR)
rep["official_check"] = chk
assert chk["applicable"] and chk["all_match"] and chk["n_checked"] == 9
eng = pd.read_csv(os.path.join(REF, "engines.csv"))
maprows = []
for r in df.itertuples():
    e = eng[eng.unit == r.unit].iloc[0]
    ud = ad.load_unit(int(r.unit))
    assert int(r.t_s_row) == int(ud["first_row"]) + int(e.hs_row), f"u{r.unit} t_s_row"
    assert int(r.t_s_row_local) == int(e.hs_row)
    assert int(r.t_s_cycle_true) == int(e.hs_cycle)
    assert int(r.t_s_official) == int(e.hs_cycle)
    maprows.append({"unit": int(r.unit), "split": r.split, "n_rows": int(r.n_rows),
                    "old_t_s_row_local(前一循环首行)": int(e.old_row),
                    "new_t_s_row_local(首个hs0行)": int(e.hs_row),
                    "new_t_s_row_global": int(r.t_s_row),
                    "true_onset_cycle": int(e.hs_cycle),
                    "old_row_shift": int(e.hs_row) - int(e.old_row),
                    "windows": int(e.windows), "val": int(e.val), "relabel_windows": int(e.relabel),
                    "all_healthy": bool(r.all_healthy), "degraded_at_start": bool(r.degraded_at_start),
                    "state_rollback": bool(r.state_rollback), "within_cycle_flip": bool(r.within_cycle_flip),
                    "onset_at_cycle_boundary": bool(r.onset_at_cycle_boundary)})
pd.DataFrame(maprows).to_csv(os.path.join(BASE, "label_mapping.csv"), index=False, encoding="utf-8-sig")
rep["per_unit_mapping_ok"] = True

# 2) 逐窗重建（固定协议）+ 旧算法复现
win = pd.read_csv(os.path.join(REF, "windows.csv"))
rows = []; relabel = []
for u in TRAIN + TEST:
    ud = ad.load_unit(u)
    cyc, hs, n = ud["cyc"], ud["hs"], ud["n_rows"]
    r = df[df.unit == u].iloc[0]
    start = int(r.t_s_row_local)
    # 旧算法（bug复现）：位置当循环号
    hs_c = pd.Series(hs).groupby(cyc).mean()
    pos = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else -1
    prev = int(np.argmax(cyc == pos)) if pos >= 0 else -1
    assert prev == int(eng[eng.unit == u].iloc[0].old_row), f"u{u} legacy repro"
    wt = np.arange(W - 1, n - 2, STR)
    if u in TRAIN:
        wt = wt[cyc[wt + 1] < 3]
        nv = int(0.2 * len(wt))
    else:
        wt = wt[wt >= W]; nv = 0
    for i, t in enumerate(wt):
        split = "test" if u in TEST else ("val" if i < nv else "train")
        y = int(t + 1 >= start); late = int(2 * (t + 1) >= n + start)
        old = int(t + 1 >= prev); old_late = int(2 * (t + 1) >= n + prev)
        cm = ud["W"][t - W + 1:t + 1].mean(0)
        rows.append([u, t, split, int(cyc[t]), int(cyc[t - W + 1] != cyc[t]), old, old_late, y, late, int(hs[t] == 0), *cm])
        if old == 1 and y == 0:
            relabel.append([u, t, split, int(cyc[t])])
mine = pd.DataFrame(rows, columns="unit wt split cycle crossing old old_late y late last_hs alt Mach TRA T2".split())
rep["n_rows_mine"] = len(mine); rep["n_rows_ref"] = len(win)
assert len(mine) == len(win) == 35834
for col in ["unit", "wt", "split", "cycle", "crossing", "old", "old_late", "y", "late", "last_hs"]:
    same = np.array_equal(mine[col].to_numpy(), win[col].to_numpy())
    rep[f"column_{col}_identical"] = bool(same)
    assert same, f"column {col} mismatch"
# 工况浮点列
cond_ok = np.allclose(mine[["alt", "Mach", "TRA", "T2"]].to_numpy(),
                      win[["alt", "Mach", "TRA", "T2"]].to_numpy(), rtol=2e-5, atol=1e-4)
rep["cond_columns_allclose"] = bool(cond_ok)
assert cond_ok, "condition columns mismatch"
rep["row_order_identical"] = True

# 3) 验收计数
tr = mine[mine.split == "train"]; va = mine[mine.split == "val"]; te = mine[mine.split == "test"]
rep["counts"] = {"train": len(tr), "val": len(va), "test": len(te),
                 "test_y_sum": int(te.y.sum()), "test_late_sum": int(te.late.sum()),
                 "old_y_sum": int(te.old.sum()), "old_late_sum": int(te.old_late.sum())}
assert (len(tr), len(va), len(te)) == (1715, 427, 33692)
assert int(te.y.sum()) == 23257 and int(te.late.sum()) == 11629
assert int(te.old.sum()) == 23701 and int(te.old_late.sum()) == 11851
per = te.groupby("unit").size().to_dict()
rep["per_unit_test_windows"] = {int(k): int(v) for k, v in per.items()}
assert per == {11: 11057, 14: 2611, 15: 7223, 20: 12801}
rl = pd.DataFrame(relabel, columns=["unit", "wt", "split", "cycle"])
rl.to_csv(os.path.join(BASE, "relabel_windows.csv"), index=False, encoding="utf-8-sig")
rep["relabel_total"] = len(rl)
rep["relabel_per_unit"] = {int(k): int(v) for k, v in rl.groupby("unit").size().items()}
assert len(rl) == 444 and rep["relabel_per_unit"] == {11: 210, 14: 28, 15: 114, 20: 92}
assert (rl.split == "test").all()  # 训练/验证窗0变化
rep["train_val_zero_change"] = True

# 4) G6区域新标签核对
z = np.load(os.path.join(G6, "windows_cond.npz")); tew = z["test"]
mk = np.load(os.path.join(G6, "g6_split_masks.npz"))
key = {(int(a), int(b)): (int(c), int(d)) for a, b, c, d in mine[mine.split == "test"][["unit", "wt", "y", "late"]].to_numpy()}
new_y = np.array([key[(int(a), int(b))][0] for a, b in tew[:, :2]])
new_late = np.array([key[(int(a), int(b))][1] for a, b in tew[:, :2]])
g6chk = pd.read_csv(os.path.join(REF, "g6_label_check.csv"))
g6rows = []
for gname in ["INTERP", "EXTRAP"]:
    m = mk[f"{gname}_test_region"]
    g6rows.append({"region": gname, "unit": 0, "n": int(m.sum()), "y": int(new_y[m].sum()),
                   "late": int(new_late[m].sum()), "old": int(tew[m, 6].sum()), "old_late": int(tew[m, 7].sum())})
    for u in TEST:
        mu = m & (tew[:, 0] == u)
        g6rows.append({"region": gname, "unit": u, "n": int(mu.sum()), "y": int(new_y[mu].sum()),
                       "late": int(new_late[mu].sum()), "old": int(tew[mu, 6].sum()), "old_late": int(tew[mu, 7].sum())})
g6mine = pd.DataFrame(g6rows)
g6mine.to_csv(os.path.join(BASE, "g6_region_relabel.csv"), index=False, encoding="utf-8-sig")
merged = g6mine.merge(g6chk, on=["region", "unit"], suffixes=("_mine", "_ref"))
g6_ok = all((merged[f"{c}_mine"] == merged[f"{c}_ref"]).all() for c in ["n", "y", "late", "old", "old_late"])
rep["g6_region_counts_match_review"] = bool(g6_ok)
assert g6_ok

rep["all_pass"] = True
json.dump(rep, open(os.path.join(BASE, "verify_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1))
print("INDEPENDENT VERIFICATION PASS")
