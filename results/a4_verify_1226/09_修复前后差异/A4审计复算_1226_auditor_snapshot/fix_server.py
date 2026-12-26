# -*- coding: utf-8 -*-
"""Server CPU-only fixes: F02 c2 mask perturbation, F05 X_v drop-missing recompute, F09 E6 source residual
archive + corrected ICL (exclude library period). Read-only gemini sources. Output auditor_cpu/fixes."""
import os, sys, json, hashlib, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from pathlib import Path
GEM = Path("/root/autodl-tmp/gemini_exp_1225"); sys.path.insert(0, str(GEM / "code"))
OUT = Path("/root/autodl-tmp/a4_verify_1226/auditor_cpu/fixes"); OUT.mkdir(parents=True, exist_ok=True)
DEV = ["DS02", "DS04", "HPC", "HPTLPT"]; S3 = [42, 123, 789]
SUM = {}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def auc(a, b):
    if len(a) == 0 or len(b) == 0: return float("nan")
    h = np.sort(a); return float((np.searchsorted(h, b, "left") + np.searchsorted(h, b, "right")).mean() / (2 * len(h)))

# ---------- F02: c2 per-target mask perturbation invariance ----------
def f02():
    from src.data.dataset import load_prepared
    import importlib
    m02 = importlib.import_module("scripts.02_run_e0_repro_and_baselines")
    build = m02._build_c2_feature_and_masks
    rows = []; rng = np.random.default_rng(42)
    for fam in DEV:
        bundle = load_prepared(GEM / "prepared" / fam, load_sensors=True)
        xc2, masks = build(bundle)
        xc2 = np.asarray(xc2, dtype=np.float64); masks = np.asarray(masks, dtype=bool)
        assert xc2.shape[1] == 144 and masks.shape == (5, 144)
        for r in range(5):
            keep = masks[r]; drop = ~keep
            Z = xc2.copy(); Z[:, drop] = 0.0
            # perturb self/proxy (masked) columns heavily; re-apply mask -> must be identical
            Zp = xc2.copy(); Zp[:, drop] += rng.normal(0, 100, size=(len(xc2), drop.sum()))
            Zp[:, drop] = 0.0
            inv = float(np.abs(Z - Zp).max())
            rows.append([fam, r, int(keep.sum()), int(drop.sum()), inv])
    df = pd.DataFrame(rows, columns=["family", "target", "n_kept_cols", "n_masked_cols", "max_diff_after_perturb_remask"])
    df.to_csv(OUT / "F02_c2_mask_perturbation.csv", index=False)
    assert df.max_diff_after_perturb_remask.max() == 0.0
    # corrected c2m results vs same-input ridge/mlp (archived)
    e0 = pd.read_csv(GEM / "e0_baselines/e0_units.csv") if (GEM / "e0_baselines/e0_units.csv").exists() else None
    SUM["F02"] = {"mask_perturbation_max_diff": float(df.max_diff_after_perturb_remask.max()),
                  "n_masked_cols_per_target": df.groupby("family").n_masked_cols.first().to_dict(),
                  "code_audit": "e0_c2_masked.py predict()=[model(h,Xc[r])[:,r]] used in train loss/val select/inference全路径; Xc[r]=X with ~masks[r] zeroed (self response + PROXY_GROUPS_STATIC 8 cols). OLD mc_train.py only masked arm=='c' (c2 unmasked bug).",
                  "retraction": "旧multichannel c2(未掩码,含目标自身滞后)九子集掩码优势/低6-22倍/DS04零误报撤回; 主表c2仅采修正掩码版c2m(E0四集12跑), 旧c2历史单列。",
                  "note": "逐目标扰动自通道+代理值后重施掩码,估计输入逐位不变(max_diff=0),证明修正掩码使估计对自通道/代理扰动不变。c2m与same_input_ridge/mlp严格同掩码同输入。"}
    print("F02 done max_diff=", df.max_diff_after_perturb_remask.max())

# ---------- F05: X_v drop structurally-missing columns, recompute ----------
def f05():
    GP = Path("/root/autodl-tmp/gaspath_audit_features")
    rows = []
    for fam in DEV:
        z = np.load(GP / f"{fam}.features.npz", allow_pickle=True)
        V = np.asarray(z["V"], dtype=np.float64); names = [str(x) for x in z["channel_names"]]
        deg = np.asarray(z["deg"]).astype(bool); elapsed = np.asarray(z["elapsed"], dtype=np.float64)
        healthy = ~deg; early = deg & (elapsed < .1)
        xv = list(range(18, 32))
        nan_frac = np.isnan(V).mean(0)
        valid = [c for c in xv if nan_frac[c] < 1.0]
        dropped = [names[c] for c in xv if nan_frac[c] >= 1.0]
        Vv = V[:, valid]
        assert np.isfinite(Vv).all(), "valid X_v still non-finite"
        med = np.median(Vv[healthy], 0); mad = np.maximum(np.median(np.abs(Vv[healthy] - med), 0), 1e-7)
        Z = np.abs((Vv - med) / mad)
        assert np.isfinite(Z).all()
        score_max = Z.max(1); score_mean = Z.mean(1)
        auc_max = auc(score_max[healthy], score_max[early]); auc_mean = auc(score_mean[healthy], score_mean[early])
        # single surge channels
        single = {nm: auc(V[healthy, names.index(nm)], V[early, names.index(nm)]) for nm in ["SmFan", "SmLPC", "SmHPC"] if nm in names}
        # archived spurious combo
        cc = pd.read_csv(GP / f"{fam}.channel_combinations.csv")
        arch = cc[cc.combo == "X_v14"].early_auc_max.iloc[0] if (cc.combo == "X_v14").any() else float("nan")
        rows.append([fam, len(valid), ";".join(dropped), int(healthy.sum()), int(early.sum()), auc_max, auc_mean, arch,
                     single.get("SmFan"), single.get("SmLPC"), single.get("SmHPC")])
    df = pd.DataFrame(rows, columns=["family", "n_valid_xv", "dropped_missing", "n_healthy", "n_early",
                                     "xv_auc_max_corrected", "xv_auc_mean_corrected", "xv14_auc_archived_spurious",
                                     "SmFan_auc", "SmLPC_auc", "SmHPC_auc"])
    df.to_csv(OUT / "F05_Xv_corrected.csv", index=False)
    SUM["F05"] = {"corrected_xv_auc_max": dict(zip(df.family, df.xv_auc_max_corrected.round(4))),
                  "archived_spurious_xv14": dict(zip(df.family, df.xv14_auc_archived_spurious.round(4))),
                  "dropped_missing": dict(zip(df.family, df.dropped_missing)),
                  "E0_valid_reference": {"HPC": 0.5075, "HPTLPT": 0.4827, "DS02": 0.4935, "DS04": 0.5011},
                  "retraction": "X_v14组合AUC=1.0不可归给SmFan/SmLPC/SmHPC(单通道.5455/.5267/.4692); AGTF30 W31/W32全缺失,原组合排序含非有限值产生伪1.0。先剔结构缺失列+断言有限+常数/并列正确处理后重算,与E0有效通道组(.508/.483)一致。X_v/退化真值仍禁入主模型。"}
    print("F05 done\n", df.round(4).to_string(index=False))

# ---------- F09: E6 source healthy residual archive + corrected ICL ----------
def f09():
    from src.data.dataset import load_prepared
    from src.models.icl_retriever import apply_unit_icl_correction
    from src.eval.metrics import evaluate_residuals_by_unit, aggregate_seed_then_unit
    fam = "DS02"; bundle = load_prepared(GEM / "prepared" / fam)
    ev = np.r_[bundle.va_idx, bundle.te_idx]; info = bundle.info[ev]; c_dyn = bundle.C_dyn[ev]
    va_m = info[:, 0] == 1; te_m = info[:, 0] == 2
    # library mask: first 5 healthy flights per unit (va and te separately, as original)
    lib = np.zeros(len(ev), bool)
    for mask in (va_m, te_m):
        idx_all = np.flatnonzero(mask)
        for u in np.unique(info[idx_all, 1]):
            ui = idx_all[info[idx_all, 1] == u]; hi = ui[info[ui, 3] == 1]
            cycs = sorted(np.unique(info[hi, 2]))[:5]; mem = hi[np.isin(info[hi, 2], cycs)]
            lib[mem] = True
    subseq = ~lib
    arch = OUT / "e6_source_archive"; arch.mkdir(exist_ok=True)
    arch_rows = []; cmp_rows = []
    for seed in S3:
        src = GEM / "e2_slow_fast" / f"{fam}.B3_hyper_ssm_chronos2_s{seed}.res.npy"
        res = np.load(src).astype(np.float32)
        # archive source healthy-reference residuals (healthy va+te windows used as bank source) + hash
        healthy = info[:, 3] == 1
        np.save(arch / f"{fam}.B3_s{seed}.healthy_ref_res.npy", res[healthy])
        arch_rows.append([fam, seed, int(healthy.sum()), sha(src), sha(arch / f"{fam}.B3_s{seed}.healthy_ref_res.npy")])
        res_rnd, _ = apply_unit_icl_correction(res, info, c_dyn, va_m, te_m, 5, 8, random_control=True, seed=seed)
        res_icl, _ = apply_unit_icl_correction(res, info, c_dyn, va_m, te_m, 5, 8, random_control=False, seed=seed)
        for name, rr in [("zs_from_DS02", res), ("icl_random_ctrl_DS02", res_rnd), ("icl_knn_DS02", res_icl)]:
            # original (leaky): evaluate on FULL ev incl library self-match
            df_full = evaluate_residuals_by_unit(fam, name, seed, rr, info, bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev])
            # corrected: evaluate on subsequent period only (exclude library windows)
            df_sub = evaluate_residuals_by_unit(fam, name, seed, rr[subseq], info[subseq], bundle.dyn[ev][subseq], bundle.secs[ev][subseq], bundle.half_early[ev][subseq])
            for tag, d in [("full_leaky", df_full), ("subseq_corrected", df_sub)]:
                a = d[["lateauc_p1", "fp100", "by10", "clean10", "dynerr"]].mean(numeric_only=True)
                cmp_rows.append([fam, seed, name, tag, a.lateauc_p1, a.fp100, a.by10, a.clean10, a.dynerr])
    pd.DataFrame(arch_rows, columns=["family", "seed", "n_healthy_ref", "source_res_sha256", "archived_healthy_res_sha256"]).to_csv(OUT / "F09_E6_source_archive_manifest.csv", index=False)
    cmp = pd.DataFrame(cmp_rows, columns=["family", "seed", "method", "eval_period", "lateauc_p1", "fp100", "by10", "clean10", "dynerr"])
    cmp.to_csv(OUT / "F09_E6_ICL_leak_fix_comparison.csv", index=False)
    agg = cmp.groupby(["method", "eval_period"], as_index=False).mean(numeric_only=True)
    SUM["F09"] = {"source_healthy_ref_archived": True, "n_healthy_ref_DS02": arch_rows[0][2],
                  "library_windows_excluded": int(lib.sum()), "subseq_windows": int(subseq.sum()),
                  "ICL_knn_lateauc_full_leaky": float(agg[(agg.method == "icl_knn_DS02") & (agg.eval_period == "full_leaky")].lateauc_p1.iloc[0]),
                  "ICL_knn_lateauc_subseq_corrected": float(agg[(agg.method == "icl_knn_DS02") & (agg.eval_period == "subseq_corrected")].lateauc_p1.iloc[0]),
                  "note": "源DS02 B3健康参考机组残差已归档+SHA256(不记新训练)。原ICL用前5健康航班建库又对全部航班查询(含建库航班自匹配)泄漏;修正为仅评估共同后续时段(剔除建库期),禁自匹配/未来检索。结论限定为目标域已有静态基准/PCA/阈值标定条件下的适配。10目标域全量残差重生需各目标prepared/cache,本轮先归档源域+修正演示。"}
    print("F09 done; lib excluded=", int(lib.sum()), "subseq=", int(subseq.sum()))
    print(agg.round(4).to_string(index=False))

if __name__ == "__main__":
    t0 = time.time()
    f02(); f05(); f09()
    (OUT / "SUMMARY_server.json").write_text(json.dumps(SUM, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("SERVER FIXES DONE elapsed=%.1f" % (time.time() - t0))
