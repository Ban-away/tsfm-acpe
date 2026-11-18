# -*- coding: utf-8 -*-
"""verify0_e5b_strata_confound.py — E5/E5b『纯窗 vs 混合窗』分层与运行模式的列线检查【零算力】

动机
----
E5b（MetroPT-3）三臂出现 mixed/pure 免阈值分数比整体反向（0.105/0.906/0.327），
与 E5（MetroPT-2022）的 2.42/2.35/1.80 相反。若直接采信，会得出
「混合窗分数抬升不成立」的错误结论。本脚本检验**分层本身是否与运行模式列线**：
若 pure 窗几乎全是 mode-0、mixed 窗几乎全是 mode-1，则 pure/mixed 对比实际测的是
「模式差异」而不是「混合差异」，该对比在两个数据集上都不可用于机制归因。

判据（运行前固定）
------------------
C1 列线度 Δ = |pure 窗 state-1 占比 − mixed 窗 state-1 占比|
   Δ >= 0.30 → 分层与模式高度列线，pure/mixed 对比不可用
   Δ <  0.10 → 分层与模式基本正交，对比可用
C2 训练集纯窗占比：若 train 纯窗 = 0，则训练/评估的窗构成范畴不同，跨数据集不可比

用法（服务器侧）：/root/miniconda3/bin/python verify0_e5b_strata_confound.py
"""
import json
import numpy as np

OUT = "/root/autodl-tmp/logs_results/verify0_e5b_strata_confound.json"


def probe(name, clean_fp, win_fp, W, n_probe=400, seed=0):
    d = np.load(clean_fp, allow_pickle=True)
    st = d["state"]
    w = np.load(win_fp, allow_pickle=True)
    starts, split, pur = w["starts"], w["split"], w["purity"]
    pure = pur >= 0.999
    rng = np.random.default_rng(seed)
    rep = {"dataset": name, "W": W, "n_windows": int(len(starts)),
           "state_levels": [int(v) for v in np.unique(st)],
           "global_state1_frac": float((st == 1).mean()), "splits": {}}
    for sv in np.unique(split):
        m = split == sv
        rep["splits"][f"split{int(sv)}"] = {
            "n": int(m.sum()), "n_pure": int((m & pure).sum()),
            "pure_share": float((m & pure).sum() / max(m.sum(), 1)),
        }
    # 以最大 split 作评估集，抽样估计 state-1 占比
    sv = np.unique(split)[-1]
    m = split == sv
    for lab, mm in (("pure", m & pure), ("mixed", m & ~pure)):
        idx = np.where(mm)[0]
        if len(idx) > n_probe:
            idx = rng.choice(idx, n_probe, replace=False)
        fr = []
        for i in idx:
            s = int(starts[i])
            seg = st[s:s + W]
            if len(seg) == W:
                fr.append(float((seg == 1).mean()))
        fr = np.array(fr)
        rep[f"test_{lab}"] = {
            "n_probe": int(len(fr)),
            "state1_frac_mean": float(fr.mean()) if len(fr) else None,
            "state1_frac_median": float(np.median(fr)) if len(fr) else None,
            "frac_windows_state1_dominant": float((fr > 0.5).mean()) if len(fr) else None,
        }
    a = rep["test_pure"]["state1_frac_mean"]
    b = rep["test_mixed"]["state1_frac_mean"]
    rep["C1_collinearity_delta"] = abs(a - b) if (a is not None and b is not None) else None
    rep["C1_verdict"] = ("COLLINEAR: 分层与模式高度列线，pure/mixed 对比不可作机制归因"
                         if rep["C1_collinearity_delta"] is not None and rep["C1_collinearity_delta"] >= 0.30
                         else "ORTHOGONAL: 分层与模式基本正交，对比可用")
    tr = [v for k, v in rep["splits"].items() if k == "split0"]
    rep["C2_train_pure_share"] = tr[0]["pure_share"] if tr else None
    rep["C2_verdict"] = ("TRAIN_NO_PURE: 训练集无纯窗，窗构成与评估集范畴不同" if tr and tr[0]["n_pure"] == 0
                         else "TRAIN_HAS_PURE")
    return rep


if __name__ == "__main__":
    res = {
        "E5b_metropt3": probe("MetroPT-3", "/root/autodl-tmp/data/MetroPT-3/metropt3_clean.npz",
                              "/root/autodl-tmp/data/MetroPT-3/metropt3_windows_alt.npz", W=60),
        "E5_metropt2022": probe("MetroPT-2022", "/root/autodl-tmp/data/metropt2022/metropt2022_clean.npz",
                                "/root/autodl-tmp/data/metropt2022/metropt2022_windows.npz", W=600),
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n[OK] -> {OUT}")
