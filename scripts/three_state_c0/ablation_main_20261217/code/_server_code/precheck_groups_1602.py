# -*- coding: utf-8 -*-
"""Codex16:02按组CPU预检（不过不发车）：②N1其余6份official-split noncross窗数 + ①T19整机留出5变体窗数。
冻结原train/val再筛同航班输入+wt+1,统计仅训练。核对Codex核定窗数。"""
import h5py, numpy as np, json, os
W = 60; STR = 60
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"
AGTF = "/root/autodl-tmp/data/AGTF30"
T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"
N1_FILES = {"DS01": "N-CMAPSS_DS01-005.h5", "DS03": "N-CMAPSS_DS03-012.h5", "DS05": "N-CMAPSS_DS05.h5",
            "DS06": "N-CMAPSS_DS06.h5", "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
N1_EXPECT = {"DS01": (1532, 382, 45245), "DS03": (2202, 550, 70418), "DS05": (1594, 398, 42371),
             "DS06": (1594, 398, 41716), "DS08a": (2115, 527, 61663), "DS08c": (2089, 522, 35057)}
def healthy(cyc):
    # window_ends(T,W,1,STR)=arange(59,T-2,60)；训练健康cyc[t+1]<3
    return [t for t in range(W - 1, len(cyc) - 2, STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
def testw(cyc):
    # N1测试window_ends filter t>=W→arange(59,T-2,60)取t>=60（从119起）
    return [t for t in range(W - 1, len(cyc) - 2, STR) if t >= W]
def t19_testw(cyc):
    # T19原脚本测试网格range(59,len-1,60)（从59起,非119）
    return list(range(W - 1, len(cyc) - 1, STR))
def nc(cyc, t):
    return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
report = {"N1": {}}
for ds, fn in N1_FILES.items():
    f = h5py.File(f"{DATA}/{fn}", "r"); Adev = f["A_dev"][:]; Atest = f["A_test"][:]
    dev_u = sorted(np.unique(Adev[:, 0]).astype(int).tolist()); test_u = sorted(np.unique(Atest[:, 0]).astype(int).tolist())
    cm = {u: Adev[Adev[:, 0] == u, 1].astype(int) for u in dev_u}
    tr = va = 0
    for u in dev_u:
        hw = healthy(cm[u]); nv = max(1, int(len(hw) * 0.2))
        va += sum(1 for t in hw[:nv] if nc(cm[u], t)); tr += sum(1 for t in hw[nv:] if nc(cm[u], t))
    cmt = {u: Atest[Atest[:, 0] == u, 1].astype(int) for u in test_u}
    te = sum(sum(1 for t in testw(cmt[u]) if nc(cmt[u], t)) for u in test_u)
    f.close()
    got = (tr, va, te); exp = N1_EXPECT[ds]
    report["N1"][ds] = {"dev_units": dev_u, "test_units": test_u, "got": got, "expected": exp, "match": got == exp}
    print(f"N1 {ds}: dev{dev_u} test{test_u} got={got} exp={exp} match={got==exp}")
# T19整机留出5变体
T19_EXPECT = {"HPTLPT": (1669, 457, 194143), "HPT": (1670, 454, 181970), "LPCHPC": (1670, 457, 229675),
              "HPC": (1673, 454, 208923), "ALL": (1665, 458, 216902)}
T19_HOLDOUT = {"HPTLPT": {1: [5,8,14], 2: [6,15,18], 3: [7,13,16]}, "HPT": {1: [1,4,7], 2: [5,11,14], 3: [9,12,18]},
               "LPCHPC": {1: [1,4,7], 2: [2,8,11], 3: [6,9,12]}, "HPC": {1: [3,6,9], 2: [4,7,13], 3: [2,5,8]},
               "ALL": {1: [9,15,18], 2: [10,13,16], 3: [2,5,8]}}
report["T19_unit_holdout"] = {}
for v in T19_EXPECT:
    idxp = f"{T19}/checkpoints/t19_{v}_full_s42_window_indices.npz"
    if not os.path.exists(idxp):
        report["T19_unit_holdout"][v] = "idx_missing"; continue
    z = np.load(idxp)
    f = h5py.File(f"{AGTF}/AGTF30_{v}.h5", "r"); Adev = f["A_dev"][:]; Atest = f["A_test"][:]
    dev_u = sorted(np.unique(Adev[:, 0]).astype(int).tolist()); test_u = sorted(np.unique(Atest[:, 0]).astype(int).tolist())
    cm = {u: Adev[Adev[:, 0] == u, 1].astype(int) for u in dev_u}
    holdout = sorted(u for fc in T19_HOLDOUT[v] for u in T19_HOLDOUT[v][fc])
    train_u = [u for u in dev_u if u not in holdout]
    ds_idx = {u: z[f"ds_u{u}"].tolist() for u in dev_u if f"ds_u{u}" in z.files}
    tr = sum(sum(1 for t in ds_idx.get(u, []) if nc(cm[u], t)) for u in train_u)
    va = sum(sum(1 for t in ds_idx.get(u, []) if nc(cm[u], t)) for u in holdout)
    cmt = {u: Atest[Atest[:, 0] == u, 1].astype(int) for u in test_u}
    te = sum(sum(1 for t in t19_testw(cmt[u]) if nc(cmt[u], t)) for u in test_u)
    f.close()
    got = (tr, va, te); exp = T19_EXPECT[v]
    report["T19_unit_holdout"][v] = {"holdout": holdout, "train_units_n": len(train_u), "got": got, "expected": exp, "match": got == exp}
    print(f"T19 {v}: holdout{holdout} train_n={len(train_u)} got={got} exp={exp} match={got==exp}")
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/precheck_groups_1602.json", "w"), ensure_ascii=False, indent=1)
print("PRECHECK_GROUPS_1602_DONE")
