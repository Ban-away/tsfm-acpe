# -*- coding: utf-8 -*-
"""P1-C 事件级评价回放（CPU，复用P1-A独立分数；协议运行前固定）。
预注册：k=3连续窗确认（第3窗结束确认一次），score<=thr重置，严格>越限；
标定=机组测试流前300窗（约1Hz×60点=5运行小时），确认健康=前300窗全y=0（回顾性确认，
不得用未来标签倒推起始期）；onset<300→不可标定记录；两模式均剔除标定期在相同后续区间评价；
寿命前5%仅回顾性参照。事件分类：FA(整段onset前)/DET(段起点>=onset)/CROSS(跨onset持续越限，另列，
不计FA也不计新检出）；未检出右删失于流终止，无告警delay=null。
误报预算（应用场景事先给定）：<=1次FA/100健康运行小时。
工况分层：KMeans(6,random_state=0,n_init=10)仅用健康训练+验证窗工况拟合；分层阈值=该层验证分数P99，
层验证窗<30回退全局P99。分位数=linear插值。
逻辑验证：用复核scores.npz(full_42)+旧标签按复核audit.py语义(common,k=3)复算events.csv核对。
"""
import os, sys, io, json
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.dirname(BASE)
ROOT = os.path.dirname(RES)
ABL = os.path.join(RES, "主配置消融_20261217")
P1A = os.path.join(ABL, "P1A_strict", "raw_scores")
REF = os.path.join(ROOT, "04_实验结果汇总", "DS02_标签与基线复核_20261218")
H5 = r"D:\Development\paper\data\main\N-CMAPSS\data_set\N-CMAPSS_DS02-006.h5"
TRAIN = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
W = 60; STR = 60
PROTOCOL = {
    "registered": "2026-12-19（查看结果前固定）",
    "k_confirm": 3, "exceed": "score > thr（严格）", "reset": "score <= thr",
    "calibration_windows": 300, "time_base": "约1Hz，每窗60点=1分钟，300窗=5运行小时",
    "confirmed_healthy": "前300窗全y=0（回顾性确认）；onset<300→不可标定",
    "eval_interval": "[300, n) 两模式相同后续区间",
    "retrospective_ref": "寿命前5%窗（仅参照，不作主口径）",
    "event_classes": {"FA": "run_end<=onset", "DET": "run_start>=onset且len>=3",
                      "CROSS": "run_start<onset<run_end（另列，不计FA/新检出）"},
    "missed": "无DET事件→漏检，右删失于流终止窗，delay=null（不记零）",
    "fa_budget_per_100_healthy_hours": 1.0,
    "fa_budget_scenario": "涡扇发动机健康监测：可容忍 nuisance 告警率≤1次/100健康运行小时（事先给定）",
    "budget_oracle": "回顾性敏感性：用测试健康段反推满足预算的最低阈值（非可部署，上界参照）",
    "stratified": {"kmeans_k": 6, "random_state": 0, "n_init": 10,
                   "fit_data": "健康训练+验证窗工况（2142×4）", "min_val_per_stratum": 30,
                   "fallback": "全局验证P99"},
    "percentile_method": "linear",
    "arms": "full×5 / no×4(s456发散剔除) / cnnae×5 / 传统pca,knn,mad,lof,ols(确定性seed0)",
    "gap_rule": "diff(wt)>60分段，不同机组/缺测/停机不串接",
}
json.dump(PROTOCOL, open(os.path.join(BASE, "p1c_protocol.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ---------- 窗口/工况重建（与P1-A划分一致） ----------
import h5py
f = h5py.File(H5, "r")
A = {"dev": f["A_dev"][:], "test": f["A_test"][:]}
Wm = {"dev": f["W_dev"][:], "test": f["W_test"][:]}
f.close()
def unit_rows(u):
    sp = "dev" if u in np.unique(A["dev"][:, 0]) else "test"
    m = A[sp][:, 0] == u
    return A[sp][m, 1].astype(int), Wm[sp][m]
train_cond = []; val_cond = []; test_cond = {}; test_wt = {}
val_order = []
for u in TRAIN:
    cyc, Wu = unit_rows(u); n = len(cyc)
    wt = np.arange(W - 1, n - 2, STR)
    wt = wt[cyc[wt + 1] < 3]
    nv = int(0.2 * len(wt))
    vw, tw = wt[:nv], wt[nv:]
    val_cond.append(np.array([Wu[t - W + 1:t + 1].mean(0) for t in vw]))
    train_cond.append(np.array([Wu[t - W + 1:t + 1].mean(0) for t in tw]))
    val_order += [(u, int(t)) for t in vw]
for u in TEST:
    cyc, Wu = unit_rows(u); n = len(cyc)
    wt = np.arange(W - 1, n - 2, STR); wt = wt[wt >= W]
    test_wt[u] = wt
    test_cond[u] = np.array([Wu[t - W + 1:t + 1].mean(0) for t in wt])
train_cond = np.concatenate(train_cond); val_cond = np.concatenate(val_cond)
km = KMeans(n_clusters=6, random_state=0, n_init=10).fit(np.concatenate([train_cond, val_cond]))
val_stratum = km.predict(val_cond)

# ---------- 事件机制 ----------
def find_runs(hit):
    runs = []; inr = False
    for i in range(len(hit) + 1):
        if i < len(hit) and hit[i]:
            if not inr: a = i; inr = True
        else:
            if inr: runs.append((a, i)); inr = False
    return runs

def replay(s, yy, wts, thr_vec, b, onset, k=3):
    """返回事件列表+指标。thr_vec标量或逐窗向量。评估区间[b,n)。"""
    n = len(s)
    hit = s > thr_vec
    hit[:b] = False
    # 缺测分段
    seg_bounds = [0] + list(np.flatnonzero(np.diff(wts) > STR) + 1) + [n]
    events = []; unconfirmed = 0
    for si in range(len(seg_bounds) - 1):
        lo, hi = seg_bounds[si], seg_bounds[si + 1]
        for a, e in find_runs(hit[lo:hi]):
            a += lo; e += lo
            if e - a >= k:
                c = a + k - 1
                if e <= onset: cls = "FA"
                elif a >= onset: cls = "DET"
                else: cls = "CROSS"
                events.append({"class": cls, "start_idx": a, "confirm_idx": c, "end_idx": e,
                               "start_wt": int(wts[a]), "confirm_wt": int(wts[c]), "end_wt": int(wts[e - 1]),
                               "duration_windows": e - a})
            else:
                unconfirmed += 1
    fa = [e for e in events if e["class"] == "FA"]
    det = [e for e in events if e["class"] == "DET"]
    cross = [e for e in events if e["class"] == "CROSS"]
    healthy_windows = max(0, onset - b)
    healthy_hours = healthy_windows / 60.0
    fa_rate = len(fa) / healthy_hours * 100 if healthy_hours > 0 else None
    first_det = det[0]["confirm_idx"] if det else None
    delay_min = (first_det - onset) if first_det is not None else None
    missed = len(det) == 0
    return {"events": events, "n_fa": len(fa), "n_det": len(det), "n_cross": len(cross),
            "unconfirmed_runs": unconfirmed, "healthy_windows": healthy_windows,
            "healthy_hours": healthy_hours, "fa_per_100h": fa_rate,
            "fa_durations_windows": [e["duration_windows"] for e in fa],
            "first_det_delay_windows": delay_min,
            "first_det_delay_hours": delay_min / 60.0 if delay_min is not None else None,
            "missed": missed, "censored_at_idx": n if missed else None,
            "cross_present": len(cross) > 0,
            "window_fpr_healthy_eval": float(hit[b:onset].mean()) if onset > b else None}

# ---------- 主回放 ----------
def arm_files():
    m = {}
    for s in [42, 123, 456, 789, 2024]:
        m[("full", s)] = os.path.join(P1A, f"p1a_full_s{s}.npz")
        m[("cnnae", s)] = os.path.join(P1A, f"p1a_cnnae_s{s}.npz")
        if s != 456: m[("no", s)] = os.path.join(P1A, f"p1a_no_s{s}.npz")
    for t in ["pca", "knn", "mad", "lof", "ols"]:
        m[(t, 0)] = os.path.join(P1A, f"p1a_{t}.npz")
    return m

events_rows = []; unit_rows_out = []; uncal = []; summ = {}
for (arm, seed), path in sorted(arm_files().items()):
    z = np.load(path)
    scores, y, units, wt, val_scores = z["scores"], z["y"], z["units"], z["wt"], z["val_scores"]
    thr_global = float(np.percentile(val_scores, 99, method="linear"))
    # 分层阈值（验证窗按P1-A顺序=u2..u18各前20%）
    assert len(val_scores) == len(val_order) == 427
    strat_thr = {}
    for r in range(6):
        m = val_stratum == r
        strat_thr[r] = float(np.percentile(val_scores[m], 99, method="linear")) if m.sum() >= 30 else thr_global
    strat_val_n = {int(r): int((val_stratum == r).sum()) for r in range(6)}
    for u in TEST:
        m = units == u
        s = scores[m]; yy = y[m]; wts = wt[m]
        assert np.array_equal(wts, test_wt[u]), f"wt mismatch {arm} u{u}"
        n = len(s)
        onset = int(np.argmax(yy)) if yy.any() else n
        tc = test_cond[u]; strat = km.predict(tc)
        thr_strat_vec = np.array([strat_thr[r] for r in strat])
        confirmed = onset >= 300 and not yy[:300].any()
        modes = {"global": (np.full(n, thr_global), 300),
                 "stratified": (thr_strat_vec, 300)}
        if confirmed:
            modes["unit300"] = (np.full(n, float(np.percentile(s[:300], 99, method="linear"))), 300)
        else:
            uncal.append({"arm": arm, "seed": seed, "unit": u, "onset_idx": onset,
                          "reason": "onset<300窗，前300窗含退化，不可标定"})
        b5 = int(n * 0.05)
        modes["ref5pct"] = (np.full(n, float(np.percentile(s[:b5], 99, method="linear"))), b5)
        # 预算匹配oracle阈值（回顾性上界，非可部署：用测试健康段标签反推阈值，仅敏感性）
        hh = max(0, onset - 300) / 60.0
        thr_match = None
        if hh > 0:
            allowed = int(np.floor(1.0 * hh / 100.0))
            cands = np.unique(np.concatenate([[thr_global], s[300:onset], [s.max() * 1.001]]))
            lo, hi = 0, len(cands) - 1
            def fa_at(t):
                hit = s > t; hit[:300] = False
                cnt = 0
                for a, e in find_runs(hit):
                    if e - a >= 3 and e <= onset: cnt += 1
                return cnt
            if fa_at(cands[hi]) <= allowed:
                while lo < hi:
                    mid = (lo + hi) // 2
                    if fa_at(cands[mid]) <= allowed: hi = mid
                    else: lo = mid + 1
                thr_match = float(cands[lo])
                modes["budget_oracle"] = (np.full(n, thr_match), 300)
        for mode, (thr_vec, b) in modes.items():
            r = replay(s, yy, wts, thr_vec, b, onset)
            for e in r["events"]:
                events_rows.append({"arm": arm, "seed": seed, "unit": u, "mode": mode, **e,
                                    "onset_idx": onset, "onset_wt": int(wts[onset]) if onset < n else None,
                                    "thr": float(thr_vec[e["start_idx"]]) if np.ndim(thr_vec) else float(thr_vec)})
            unit_rows_out.append({"arm": arm, "seed": seed, "unit": u, "mode": mode,
                                  "n_windows": n, "onset_idx": onset, "cal_b": b, "confirmed_healthy": bool(confirmed),
                                  "thr_global": thr_global,
                                  "thr_mode_value": float(np.percentile(s[:b], 99, method="linear")) if mode in ("unit300", "ref5pct") else None,
                                  **{k: r[k] for k in ["n_fa", "n_det", "n_cross", "unconfirmed_runs",
                                     "healthy_windows", "healthy_hours", "fa_per_100h",
                                     "first_det_delay_windows", "first_det_delay_hours", "missed",
                                     "censored_at_idx", "cross_present", "window_fpr_healthy_eval"]},
                                  "fa_budget_ok": (r["fa_per_100h"] is not None and r["fa_per_100h"] <= 1.0)})
            if mode == "budget_oracle":
                unit_rows_out[-1]["thr_budget_oracle"] = thr_match
    # 汇总（global模式，机组等权）
    ug = [r for r in unit_rows_out if r["arm"] == arm and r["seed"] == seed and r["mode"] == "global"]
    fa_rates = [r["fa_per_100h"] for r in ug if r["fa_per_100h"] is not None]
    delays = [r["first_det_delay_hours"] for r in ug if r["first_det_delay_hours"] is not None]
    summ[f"{arm}_s{seed}"] = {
        "thr_global": thr_global, "strat_val_n": strat_val_n,
        "fa_per_100h_mean": float(np.mean(fa_rates)) if fa_rates else None,
        "fa_per_100h_per_unit": {str(r["unit"]): r["fa_per_100h"] for r in ug},
        "det_units": sum(1 for r in ug if not r["missed"]), "missed_units": sum(1 for r in ug if r["missed"]),
        "median_delay_hours": float(np.median(delays)) if delays else None,
        "budget_ok_units": sum(1 for r in ug if r["fa_budget_ok"]),
        "cross_total": sum(r["n_cross"] for r in ug)}
pd.DataFrame(events_rows).to_csv(os.path.join(BASE, "events.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(unit_rows_out).to_csv(os.path.join(BASE, "per_unit_metrics.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(uncal).to_csv(os.path.join(BASE, "uncalibratable.csv"), index=False, encoding="utf-8-sig")
json.dump(summ, open(os.path.join(BASE, "summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ---------- 逻辑验证：复核audit.py语义（common,k=3,full_42,旧标签） ----------
pr = np.load(os.path.join(REF, "scores.npz"))
sc, p = pr["full_42"].T
win = pd.read_csv(os.path.join(REF, "windows.csv")); te = win[win.split == "test"]
Y = te.y.to_numpy().astype(bool)  # 复核用旧标签O
O = te.old.to_numpy().astype(bool)
ev_ref = pd.read_csv(os.path.join(REF, "events.csv"))
val_rows = []
for u in TEST:
    m = te.unit.to_numpy() == u
    z = sc[m]; hit = p[m].astype(bool)
    j = int(Y[m].argmax()); b = 300  # 复核audit.py用核定标签Y定onset
    hit[:b] = False
    runs = find_runs(hit)
    ev = np.array([a + 2 for a, e in runs if e - a >= 3])
    fe = int((ev < j).sum()); rate = fe * 6000 / (j - b)
    first = (ev[0] - j) / 60 if len(ev) else np.nan
    post = (ev[ev >= j][0] - j) / 60 if (ev >= j).any() else np.nan
    pos = int((ev >= j).any())
    ref = ev_ref[(ev_ref.arm == "full") & (ev_ref.seed == 42) & (ev_ref.unit == u) &
                 (ev_ref["mode"] == "common") & (ev_ref.k == 3)].iloc[0]
    ok = (fe == int(ref.false_events) and abs(rate - ref.rate) < 1e-6 and
          abs(first - ref.first) < 1e-6 and pos == int(ref.positive) and
          (np.isnan(post) and np.isnan(ref.post) or abs(post - ref.post) < 1e-6))
    val_rows.append({"unit": u, "false_events_mine": fe, "ref": int(ref.false_events),
                     "rate_mine": rate, "rate_ref": float(ref.rate), "match": bool(ok)})
json.dump({"logic_validation_vs_review": val_rows,
           "all_match": all(v["match"] for v in val_rows)},
          open(os.path.join(BASE, "logic_validation.json"), "w", encoding="utf-8"), indent=1)
print("events:", len(events_rows), "unit rows:", len(unit_rows_out), "uncalibratable:", len(uncal))
print("logic validation:", json.dumps(val_rows, ensure_ascii=False))
for k in ["full_s42", "no_s42", "cnnae_s42", "pca_s0"]:
    print(k, json.dumps(summ[k], ensure_ascii=False)[:300])
print("DONE")
