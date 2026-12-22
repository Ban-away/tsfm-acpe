# -*- coding: utf-8 -*-
"""T35 CPU同协议工况回归(OLS)+PCA各13项（seed42基线参考种子，确定性）。
13项=8 N-CMAPSS非DS02(DS01/03/04/05/06/07/08a/08c,T21 noncross分区)+5 AGTF30部件留出(ALL/HPC/HPT/HPTLPT/LPCHPC,T19 unit_holdout分区)。
同协议：健康训练统计(float64总体std+1e-6,先划分后拟合)、不跨航班noncross、独立验证P99(linear,严格>)、p1a_eval共同评价。
OLS=p1a_ols口径(逐通道对逐点工况4+截距lstsq拟合raw,评分normalized窗减raw pred窗均残差平方通道max)；
PCA=p1a_pca口径(840维标准化展平窗n_components=10 svd_solver=full重构MSE通道max)。
核对units/wt/y/yl+strict_stats哈希 vs T21/T19已有产物；失败留证。严禁默认DS02路径。仅CPU。
用法: python t35_baselines.py [--precheck-only] [--items DS01,ALL,...]
"""
import os, sys, io, json, glob, hashlib, argparse, traceback
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.dirname(BASE)
ABL = os.path.join(RES, "主配置消融_20261217")
sys.path.insert(0, HERE)
sys.path.insert(0, r"D:\Development\paper\code\src")
import p1a_eval
from sklearn.decomposition import PCA
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
import h5py

W = 60; STR = 60; N_W = 4; SEED = 42
NCMAPSS = ["DS01", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
AGTF30 = ["ALL", "HPC", "HPT", "HPTLPT", "LPCHPC"]
NC_PATHS = {"DS01": "N-CMAPSS_DS01-005.h5", "DS03": "N-CMAPSS_DS03-012.h5", "DS04": "N-CMAPSS_DS04.h5",
            "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5", "DS07": "N-CMAPSS_DS07.h5",
            "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
NC_DATA = r"D:\Development\paper\data\main\N-CMAPSS\data_set"
AG_DATA = r"D:\Development\paper\data\main\AGTF30"
EXPECTED = {"DS01": (1532, 382, 45245), "DS03": (2202, 550, 70418), "DS04": (2089, 520, 59697),
            "DS05": (1594, 398, 42371), "DS06": (1594, 398, 41716), "DS07": (1594, 398, 47484),
            "DS08a": (2115, 527, 61663), "DS08c": (2089, 522, 35057)}

def log(m): print(m, flush=True)

def locate_t21(ds):
    for rd in sorted(glob.glob(os.path.join(ABL, "T21_noncross_round*"))):
        if os.path.exists(os.path.join(rd, "raw_scores", f"nc_{ds}_full_s42.npz")):
            return rd
    return None

def stats_hash(mx, sx, mw, sw):
    return hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest()

def fit_ols_pca(tr_x, tr_cond_pt, va_x, va_cond_pt, te_x_by_u, te_cond_by_u):
    """tr_x raw train windows (n,60,14); tr_cond_pt raw pointwise cond (n*60,4).
    va_x/te_x normalized windows; va_cond_pt/te_cond raw pointwise cond. 返回val/test OLS+PCA分数。"""
    mx = tr_x.mean(axis=(0, 1)); sx = tr_x.std(axis=(0, 1), ddof=0) + 1e-6
    # OLS（p1a_ols口径：拟合raw sensor~raw cond+截距；评分normalized窗减raw pred）
    tr_rows = tr_x.reshape(-1, 14)
    Xc = np.column_stack([tr_cond_pt, np.ones(len(tr_cond_pt))])
    coef = np.linalg.lstsq(Xc, tr_rows, rcond=None)[0]   # (5,14)
    def ols_score(n, cond_rows):
        X = np.column_stack([cond_rows, np.ones(len(cond_rows))])
        pred = X @ coef
        # 量纲修正：标准化残差 = (raw - pred)/sx = n - (pred-mx)/sx（旧版n直接减raw pred量纲错误，作废）
        resid = (n.reshape(-1, 14) - (pred - mx) / sx) ** 2
        return resid.reshape(len(n), W, 14).mean(axis=1).max(axis=1)
    # PCA（840维标准化展平窗）
    def norm(xw): return (xw - mx) / sx
    tr_n = np.stack([norm(x) for x in tr_x])
    tr_flat = tr_n.reshape(len(tr_n), -1)
    pca = PCA(n_components=10, svd_solver="full"); pca.fit(tr_flat)
    def pca_score(n):
        flat = n.reshape(len(n), -1)
        rec = pca.inverse_transform(pca.transform(flat))
        mse = ((flat - rec) ** 2).reshape(len(n), W, 14).mean(axis=1)
        return mse.max(axis=1)
    va_n = np.stack([norm(x) for x in va_x])
    out = {}
    out["ols"] = {"val": ols_score(va_n, va_cond_pt),
                  "test": {u: ols_score(np.stack([norm(x) for x in te_x_by_u[u]]), te_cond_by_u[u]) for u in te_x_by_u}}
    out["pca"] = {"val": pca_score(va_n),
                  "test": {u: pca_score(np.stack([norm(x) for x in te_x_by_u[u]])) for u in te_x_by_u},
                  "explained_variance_ratio": pca.explained_variance_ratio_.tolist()}
    return out, coef

def save_item(item, method, ev, val_scores, test_scores, units_arr, wt_arr, y, yl, stats_meta, extra):
    tag = f"t35_{item}_{method}_s{SEED}"
    cfg = {"arm": method, "item": item, "seed": SEED, "deterministic": True, "strict_stats": stats_meta,
           "threshold_p99": ev["threshold_p99"], "percentile_method": "linear", "protocol": "noncross_strict_valP99", **extra}
    json.dump(cfg, open(os.path.join(BASE, "configs", tag + ".json"), "w"), indent=1, default=str)
    np.savez(os.path.join(BASE, "raw_scores", tag + ".npz"), scores=test_scores, y=y, yl=yl,
             val_scores=val_scores, units=units_arr, wt=wt_arr)
    ps = {"arm": tag, "item": item, "method": method, "seed": SEED, "composite5": ev["composite5"],
          "converged": True, "p1a_eval": ev, "strict_stats": stats_meta}
    json.dump(ps, open(os.path.join(BASE, "per_seed", tag + ".json"), "w"), indent=1, default=str)
    json.dump(ev, open(os.path.join(BASE, "per_seed", tag + ".p1a_eval.json"), "w"), indent=1, default=str)
    return {"item": item, "method": method, "composite5": ev["composite5"], "threshold_p99": ev["threshold_p99"],
            "auc_full": ev["auc_full"], "auc_early": ev["auc_early"], "auc_late": ev["auc_late"],
            "f1": ev["confusion"]["f1"], "fpr": ev["confusion"]["fpr"], "recall": ev["confusion"]["recall"]}

def ncmappss_item(ds, precheck_only):
    rd = locate_t21(ds)
    cfg_ref = json.load(open(os.path.join(rd, "configs", f"nc_{ds}_full_s42.json"), encoding="utf-8"))
    ref_hash = (cfg_ref.get("strict_stats") or {}).get("stats_sha256")
    ref_npz = np.load(os.path.join(rd, "raw_scores", f"nc_{ds}_full_s42.npz"))
    path = os.path.join(NC_DATA, NC_PATHS[ds])
    cfg = load_config(None, {"data.kind": "ncmapss", "data.path": path, "data.dataset": ds})
    adapter = get_adapter(cfg)
    labels_df, _ = build_or_load(adapter, os.path.join(BASE, "cache_v2"), dataset=ds, window_len=W, stride=STR)
    us = adapter.all_units_in_file()
    tu = sorted(u for u, sp in us if sp == "dev"); TEST = sorted(u for u, sp in us if sp == "test")
    train_w = []; val_w = []
    ud_cache = {}
    for u in tu:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :N_W], ud["cyc"]
        ud_cache[u] = ud
        wt = window_ends(X.shape[0], W, 1, STR)
        uw = [(t, X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)) for t in wt if t + 1 < len(cyc) and cyc[t + 1] < 3]
        nv = max(1, int(len(uw) * 0.2))
        nc = lambda t: cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
        val_w.extend((u, t, xw, ww) for (t, xw, ww) in uw[:nv] if nc(t))
        train_w.extend((u, t, xw, ww) for (t, xw, ww) in uw[nv:] if nc(t))
    tr_x = np.stack([xw for _, _, xw, _ in train_w]).astype(np.float64)
    tr_cond_pt = np.concatenate([ud_cache[u]["W"][t - W + 1:t + 1, :N_W] for u, t, _, _ in train_w])
    _tc = np.stack([ww for _, _, _, ww in train_w]).astype(np.float64)
    mx = tr_x.mean(axis=(0, 1)); sx = tr_x.std(axis=(0, 1), ddof=0) + 1e-6
    mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
    sh = stats_hash(mx, sx, mw, sw)
    stats_meta = {"n_train_windows": len(train_w), "n_sample_points": int(tr_x.shape[0] * W),
                  "accum_dtype": "float64", "std_definition": "population(ddof=0)+1e-6",
                  "stats_sha256": sh, "health_criterion": "cyc<3", "fit_after_split": True, "noncross_flight": True}
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :N_W], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        wt = np.array([t for t in wt if cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]])
        lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        test_data[u] = {"X": X, "Wm": Wm, "wt": wt, "y": (wt + 1) >= t_s,
                        "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
    units_arr = np.concatenate([np.full(len(test_data[u]["wt"]), u) for u in TEST])
    wt_arr = np.concatenate([test_data[u]["wt"] for u in TEST])
    y = np.concatenate([test_data[u]["y"] for u in TEST]); yl = np.concatenate([test_data[u]["yl"] for u in TEST])
    counts = (len(train_w), len(val_w), len(y))
    verify = {"item": ds, "round": os.path.basename(rd), "counts_actual": counts, "counts_expected": EXPECTED[ds],
              "counts_match": counts == EXPECTED[ds], "stats_hash": sh, "ref_hash": ref_hash,
              "hash_match": sh == ref_hash,
              "test_units_match": np.array_equal(units_arr, ref_npz["units"]),
              "test_wt_match": np.array_equal(wt_arr, ref_npz["wt"]),
              "test_y_match": np.array_equal(y, ref_npz["y"]), "test_yl_match": np.array_equal(yl, ref_npz["yl"])}
    log(f"[{ds}] counts={counts} exp={EXPECTED[ds]} hash_match={verify['hash_match']} "
        f"units/wt/y/yl={verify['test_units_match']}/{verify['test_wt_match']}/{verify['test_y_match']}/{verify['test_yl_match']}")
    # 拟合前断言：与full42逐项一致（尤其DS03/08a），不符即FAILED留证不拟合
    assert verify["counts_match"], f"{ds} 窗数不符 {counts} != {EXPECTED[ds]}"
    assert verify["hash_match"], f"{ds} strict_stats哈希不符 {sh[:16]} != {str(ref_hash)[:16]}"
    assert verify["test_units_match"] and verify["test_wt_match"] and verify["test_y_match"] and verify["test_yl_match"], f"{ds} test units/wt/y/yl与full42不符"
    if precheck_only:
        return {"verify": verify}
    va_x = np.stack([xw for _, _, xw, _ in val_w])
    va_cond_pt = np.concatenate([ud_cache[u]["W"][t - W + 1:t + 1, :N_W] for u, t, _, _ in val_w])
    te_x = {u: np.stack([test_data[u]["X"][t - W + 1:t + 1] for t in test_data[u]["wt"]]) for u in TEST}
    te_cond = {u: np.concatenate([test_data[u]["Wm"][t - W + 1:t + 1] for t in test_data[u]["wt"]]) for u in TEST}
    scores, coef = fit_ols_pca(tr_x, tr_cond_pt, va_x, va_cond_pt, te_x, te_cond)
    rows = []
    for method in ["ols", "pca"]:
        all_s = np.concatenate([scores[method]["test"][u] for u in TEST])
        ev = p1a_eval.full_eval(all_s, scores[method]["val"], y, yl, units_arr)
        extra = {"coef_shape": list(coef.shape)} if method == "ols" else {"explained_variance_ratio": scores[method]["explained_variance_ratio"]}
        rows.append(save_item(ds, method, ev, scores[method]["val"], all_s, units_arr, wt_arr, y, yl, stats_meta, extra))
    return {"verify": verify, "results": rows}

def agtf30_item(variant, precheck_only):
    t19 = os.path.join(ABL, "T19_unit_holdout")
    tag_ref = f"t19_{variant}_full_s42"
    cfg_ref = json.load(open(os.path.join(t19, "configs", tag_ref + ".json"), encoding="utf-8"))
    ref_hash = (cfg_ref.get("strict_stats") or {}).get("stats_sha256")
    ref_npz = np.load(os.path.join(t19, "raw_scores", tag_ref + ".npz"))
    pk = np.load(os.path.join(t19, "checkpoints", tag_ref + "_partition_keys.npz"), allow_pickle=True)
    tk = np.load(os.path.join(t19, "checkpoints", tag_ref + "_test_keys.npz"), allow_pickle=True)
    train_keys = [(int(u), int(t)) for u, t in pk["train_keys"]]
    val_keys = [(int(u), int(t)) for u, t in pk["val_keys"]]
    test_keys = [(int(u), int(t)) for u, t in tk["test_keys"]]
    f = h5py.File(os.path.join(AG_DATA, f"AGTF30_{variant}.h5"), "r")
    A_dev = f["A_dev"][:]; A_test = f["A_test"][:]
    Xs_dev = f["X_s_dev"][:]; Xs_test = f["X_s_test"][:]
    W_dev = f["W_dev"][:]; W_test = f["W_test"][:]
    dev_units = sorted(np.unique(A_dev[:, 0]).astype(int).tolist())
    test_units = sorted(np.unique(A_test[:, 0]).astype(int).tolist())
    def unit_rows(u, sp):
        A = A_dev if sp == "dev" else A_test; Xs = Xs_dev if sp == "dev" else Xs_test; Wm = W_dev if sp == "dev" else W_test
        m = A[:, 0] == u
        return dict(X=Xs[m].astype(np.float32), W=Wm[m, :N_W].astype(np.float32), cyc=A[m, 1].astype(int), hs=A[m, 3].astype(float))
    ud_cache = {}
    def get_ud(u, sp):
        if (u, sp) not in ud_cache: ud_cache[(u, sp)] = unit_rows(u, sp)
        return ud_cache[(u, sp)]
    tr_x = np.stack([get_ud(u, "dev")["X"][t - W + 1:t + 1] for u, t in train_keys]).astype(np.float64)
    tr_cond_pt = np.concatenate([get_ud(u, "dev")["W"][t - W + 1:t + 1] for u, t in train_keys])
    _tc = np.stack([get_ud(u, "dev")["W"][t - W + 1:t + 1].mean(0) for u, t in train_keys]).astype(np.float64)
    mx = tr_x.mean(axis=(0, 1)); sx = tr_x.std(axis=(0, 1), ddof=0) + 1e-6
    mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
    sh = stats_hash(mx, sx, mw, sw)
    stats_meta = {"n_train_windows": len(train_keys), "n_sample_points": int(tr_x.shape[0] * W),
                  "accum_dtype": "float64", "std_definition": "population(ddof=0)+1e-6",
                  "stats_sha256": sh, "health_criterion": "hs==1", "fit_after_split": True, "noncross_flight": True,
                  "partition_source": "T19_unit_holdout partition_keys reused"}
    test_data = {}
    for u in test_units:
        ud = get_ud(u, "test"); X, hs, cyc = ud["X"], ud["hs"], ud["cyc"]
        wt = np.array([t for (uu, t) in test_keys if uu == u])
        z = np.flatnonzero(hs == 0); t_s = int(z[0]) if len(z) else len(X)
        test_data[u] = {"X": X, "Wm": ud["W"], "wt": wt, "y": (wt + 1) >= t_s, "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
    units_arr = np.concatenate([np.full(len(test_data[u]["wt"]), u) for u in test_units])
    wt_arr = np.concatenate([test_data[u]["wt"] for u in test_units])
    y = np.concatenate([test_data[u]["y"] for u in test_units]); yl = np.concatenate([test_data[u]["yl"] for u in test_units])
    verify = {"item": variant, "counts_actual": (len(train_keys), len(val_keys), len(y)),
              "ref_train_val": (cfg_ref.get("train_windows"), cfg_ref.get("val_windows")),
              "stats_hash": sh, "ref_hash": ref_hash, "hash_match": sh == ref_hash,
              "test_units_match": np.array_equal(units_arr, ref_npz["units"]),
              "test_wt_match": np.array_equal(wt_arr, ref_npz["wt"]),
              "test_y_match": np.array_equal(y, ref_npz["y"]), "test_yl_match": np.array_equal(yl, ref_npz["yl"])}
    log(f"[{variant}] train/val/test={verify['counts_actual']} hash_match={verify['hash_match']} "
        f"units/wt/y/yl={verify['test_units_match']}/{verify['test_wt_match']}/{verify['test_y_match']}/{verify['test_yl_match']}")
    f.close()
    # 拟合前断言：strict哈希+test对齐+train/val计数与full42一致（float32转换已在unit_rows）
    assert verify["hash_match"], f"{variant} strict_stats哈希不符 {sh[:16]} != {str(ref_hash)[:16]}（检查float32转换）"
    assert verify["test_units_match"] and verify["test_wt_match"] and verify["test_y_match"] and verify["test_yl_match"], f"{variant} test units/wt/y/yl与full42不符"
    assert (len(train_keys), len(val_keys)) == tuple(verify["ref_train_val"]), f"{variant} train/val计数不符 {verify['counts_actual'][:2]} != {verify['ref_train_val']}"
    if precheck_only:
        return {"verify": verify}
    va_x = np.stack([get_ud(u, "dev")["X"][t - W + 1:t + 1] for u, t in val_keys])
    va_cond_pt = np.concatenate([get_ud(u, "dev")["W"][t - W + 1:t + 1] for u, t in val_keys])
    te_x = {u: np.stack([test_data[u]["X"][t - W + 1:t + 1] for t in test_data[u]["wt"]]) for u in test_units}
    te_cond = {u: np.concatenate([test_data[u]["Wm"][t - W + 1:t + 1] for t in test_data[u]["wt"]]) for u in test_units}
    scores, coef = fit_ols_pca(tr_x, tr_cond_pt, va_x, va_cond_pt, te_x, te_cond)
    rows = []
    for method in ["ols", "pca"]:
        all_s = np.concatenate([scores[method]["test"][u] for u in test_units])
        ev = p1a_eval.full_eval(all_s, scores[method]["val"], y, yl, units_arr)
        extra = {"coef_shape": list(coef.shape)} if method == "ols" else {"explained_variance_ratio": scores[method]["explained_variance_ratio"]}
        rows.append(save_item(variant, method, ev, scores[method]["val"], all_s, units_arr, wt_arr, y, yl, stats_meta, extra))
    return {"verify": verify, "results": rows}

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--precheck-only", action="store_true")
    pa.add_argument("--items", type=str, default="")
    args = pa.parse_args()
    items = args.items.split(",") if args.items else (NCMAPSS + AGTF30)
    manifest = {"seed": SEED, "protocol": "noncross_strict_valP99_p1a_eval", "methods": ["ols", "pca"],
                "items": {}, "failures": []}
    for it in items:
        try:
            if it in NCMAPSS:
                r = ncmappss_item(it, args.precheck_only)
            elif it in AGTF30:
                r = agtf30_item(it, args.precheck_only)
            else:
                log(f"unknown item {it}"); continue
            manifest["items"][it] = r
        except Exception as e:
            tb = traceback.format_exc()
            log(f"[{it}] FAILED: {e}\n{tb}")
            fp = os.path.join(BASE, "per_seed", f"t35_{it}_FAILED.json")
            json.dump({"item": it, "status": "failed", "error": str(e), "traceback": tb}, open(fp, "w"), indent=1)
            manifest["failures"].append({"item": it, "error": str(e)})
        json.dump(manifest, open(os.path.join(BASE, "manifest.json"), "w"), indent=1, ensure_ascii=False, default=str)
    # summary
    summ = {}
    for it, r in manifest["items"].items():
        if "results" in r:
            summ[it] = {row["method"]: row for row in r["results"]}
    json.dump({"summary": summ, "verify": {it: r["verify"] for it, r in manifest["items"].items()},
               "failures": manifest["failures"]},
              open(os.path.join(BASE, "summary", "t35_summary.json"), "w"), indent=1, ensure_ascii=False, default=str)
    log(f"DONE items={len(manifest['items'])} failures={len(manifest['failures'])} precheck_only={args.precheck_only}")

if __name__ == "__main__":
    main()
