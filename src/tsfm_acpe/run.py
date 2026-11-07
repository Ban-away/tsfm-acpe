# -*- coding: utf-8 -*-
"""全流程单入口编排器（SOP §四 第 4 步的执行体）。

用法：
  python -m tsfm_acpe.run --config configs/e00b_corrected.yaml [--run-id ID] [--skip-l]
                          [-o calib.alpha=0.01 ...] [--stage q|l|decision|eval|all]

流程：labels(G5) → 逐 unit[装载→窗口→Q打分(缓存)→L打分(缓存,可选)] → 校准(双红线) →
      CUSUM → 合流 → 四级状态/归因 → 指标(ADR-0001 口径) → 门判定 → report/metrics/账本行。

缓存策略（执行计划 §五）：L 分数每(数据,机组,窗口,配置)只算一次存 npz；
Q/校准/CUSUM/合流全部可在缓存上重跑（纯 CPU 分钟级）——调参轮不占 GPU。
"""
import argparse
import json
import os
import sys
import time
import numpy as np

from .config import load_config, make_run_id, config_hash, dump_resolved, git_commit
from .data import get_adapter
from .data import labels as L
from .data.windowing import window_ends, build_masks, qh_mask_from_T, cache_key, save_cache, load_cache
from .branches.q_baseline import QBaseline
from .calib.conformal import fit_threshold, segment_for
from .decision.cusum import fit_params, run_cusum
from .decision.fusion import persist_confirm, fuse_anomaly, episodes_from, classify_episodes
from .decision.states import four_levels, attribute_channels
from .eval import metrics as M
from .eval.evaluate import summarize_units, gate_check, write_report

REPORT_LOG = []


def log(s):
    print(s, flush=True)
    REPORT_LOG.append(str(s))


def _data_crc_short(cfg):
    man = cfg["data"].get("crc_manifest")
    p = cfg["data"].get("path")
    if man and p and os.path.exists(man):
        try:
            with open(man, "r", encoding="utf-8") as f:
                d = json.load(f)
            name = os.path.basename(p)
            if isinstance(d, list):  # crc_audit.json 列表格式：[{file, local_crc, ...}]
                for item in d:
                    if isinstance(item, dict) and name in str(item.get("file", "")):
                        return str(item.get("local_crc") or item.get("crc32") or "-")[:8]
            elif isinstance(d, dict):
                for k, v in d.items():
                    if name in str(k):
                        crc = v.get("crc32") if isinstance(v, dict) else v
                        return str(crc)[:8]
        except Exception:
            pass
    return "-"


def _role_of(u, cfg):
    for role, units in cfg["data"]["splits"].items():
        if u in units:
            return role
    return "extra"


def run_pipeline(cfg, run_id=None, stage="all", skip_l=False, ledger_issue=""):
    run_id = run_id or make_run_id(cfg)
    cfg["_meta"]["commit"] = git_commit()
    out_root = cfg["run"]["out_root"]
    run_dir = os.path.join(out_root, run_id)
    dump_resolved(cfg, run_dir)
    cache_dir = os.path.join(out_root, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    log(f"== run {run_id} | commit {cfg['_meta']['commit']} | stage={stage} ==")

    adapter = get_adapter(cfg)
    tgt_names, cov_names = adapter.var_names()

    # ---------- M1 装载（可选；enabled 时 z'/ν/h_err 接管 L/Q_det 槽） ----------
    m1 = None
    if cfg.get("m1", {}).get("enabled") and not skip_l:
        from .branches.m1_model import M1Wrapper
        try:
            m1 = M1Wrapper(cfg)
            m1.load(cfg["l"].get("model", "amazon/chronos-2"),
                    device_map=cfg["l"].get("device_map", "cuda"), n_channels=len(tgt_names))
            log(f"== M1 装载：metaref={m1.metaref_on} lora={m1.lora_on} type={m1.type_on} aux={m1.aux_on} ==")
        except Exception as e:
            log(f"== M1 装载失败（{e}）→ 退回 Q+L ==")
            m1 = None

    # ---------- 标签（G5） ----------
    labels_df, chk = L.build_or_load(adapter, cache_dir, cfg["data"].get("dataset"))
    labels_ok = chk.get("all_match", True) if chk.get("applicable") else True
    log(f"== 标签: {chk} ==")

    units = cfg["data"]["units"] or [u for u in adapter.units() if _role_of(u, cfg) != "train"]
    W, H, stride = cfg["window"]["W"], cfg["window"]["H"], cfg["window"]["stride"]
    per_unit = {}
    ms_l = None
    skip_l = skip_l or not cfg["l"]["enabled"]

    for u in units:
        t0 = time.time()
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        Tn = X.shape[0]
        wt = window_ends(Tn, W, H, stride)
        rows_local = wt + H
        rows_global = rows_local + ud["first_row"]
        cyc_at = cyc[rows_local] if cyc is not None and len(cyc) else np.zeros(len(wt), int)
        lab = None
        try:
            lab = L.label_row(labels_df, u)
            t_s_cycle = int(lab.t_s_cycle)
        except Exception:
            t_s_cycle = Tn  # 无标签（Petrobras）：全程视为健康段
        qh_rows = qh_mask_from_T(cyc, ud.get("hs"), ud.get("T"),
                                 getattr(lab, "deg_cols", []) or [], ) if ud.get("T") is not None else None
        masks = build_masks(len(wt), rows_local, cyc_at, max(t_s_cycle, 1), cfg,
                            qh_rows=qh_rows[rows_local] if qh_rows is not None else None)
        X_end = X[wt]
        W_end = Wm[wt] if Wm is not None and Wm.shape[1] else np.zeros((len(wt), 0), np.float32)

        rec = dict(role=_role_of(u, cfg), n_win=len(wt), t_s_cycle=t_s_cycle,
                   first_row=ud["first_row"], rows=rows_local, rows_global=rows_global, cyc_at=cyc_at)

        # ---------- Q 支路（缓存） ----------
        qkey = cache_key(cfg["data"].get("dataset", "ds"), u, stride,
                         {"W": W, "H": H, "q": dict(cfg["q"])})
        qpath = os.path.join(cache_dir, f"q_{qkey}.npz")
        cached = load_cache(qpath) if stage in ("all", "q", "decision", "eval") else None
        if cached is not None:
            rec.update(scores=cached["scores"], scores_det=cached["scores_det"],
                       bins=cached["bins"], per_ch=cached["per_ch"])
        else:
            qb = QBaseline.from_cfg(cfg)
            out = qb.fit_score(X_end, W_end)
            rec.update(scores=out["scores"], scores_det=out["scores_det"],
                       bins=out["bins"], per_ch=out["per_ch"])
            save_cache(qpath, **{k: v for k, v in out.items()})
        rec["masks"] = masks

        # ---------- L 支路（缓存，可选） ----------
        lkey = cache_key(cfg["data"].get("dataset", "ds"), u, stride,
                         {"W": W, "H": H, "l": {k: v for k, v in cfg["l"].items() if k != "device_map"}})
        lpath = os.path.join(cache_dir, f"l_{lkey}.npz")
        lc = load_cache(lpath)
        if lc is not None:
            rec["zl"] = lc["z_norm"]
            rec["l_rows_offset"] = int(lc["rows"][0] - rows_local[0]) if len(lc["rows"]) else 0
            ms_l = float(lc["ms_per_window"]) if "ms_per_window" in lc else ms_l
        elif not skip_l:
            try:
                from .branches.l_forecast import LForecast, chronos_available
                if chronos_available():
                    lf = LForecast.from_cfg(cfg)
                    lo = lf.score_unit(X, Wm if Wm.shape[1] else np.zeros((Tn, 1), np.float32),
                                       wt, cov_names or ["w0"], log=log)
                    rec["zl"] = lo["z_norm"]
                    ms_l = lo["ms_per_window"]
                    if cfg["l"]["cache"]:
                        save_cache(lpath, rows=lo["rows"], z_norm=lo["z_norm"], z_res=lo["z_res"],
                                   ms_per_window=np.float64(lo["ms_per_window"]))
                    log(f"  unit {u}: L 打分 {lo['total_s']:.0f}s（{lo['ms_per_window']:.1f} ms/窗）")
                else:
                    log(f"  unit {u}: chronos 不可用 → 仅 Q 支路")
            except Exception as e:
                log(f"  unit {u}: L 支路失败（{e}）→ 仅 Q 支路")
        per_unit[u] = rec
        if m1 is not None:
            try:
                n_cyc = cfg["eval"]["far_baseline_cycles"]
                ref_rows = cyc < n_cyc
                mu_ref = X[ref_rows].mean(axis=0) if ref_rows.sum() else X[:W].mean(axis=0)
                sd_ref = X[ref_rows].std(axis=0) if ref_rows.sum() else X[:W].std(axis=0)
                type_ids = (np.arange(len(tgt_names)) % 5).astype(np.float32) if m1.type_on else None
                mo = m1.score_unit(X, Wm if Wm.shape[1] else np.zeros((Tn, 1), np.float32),
                                   wt, cov_names or ["w0"], mu_ref, sd_ref, type_ids=type_ids, log=log)
                rec["zl"] = mo["z_prime"]             # z' → L 槽（决策/指标原机器复用）
                rec["scores_det"] = mo["nu_scalar"]   # ν → Q_det 槽（CUSUM/共形原机器复用）
                rec["nu_vec"] = mo["nu_vec"]
                if "h_err" in mo:
                    rec["h_err"] = mo["h_err"]
                ms_l = mo["ms_per_window"]
                log(f"  unit {u}: M1 打分 {mo['ms_per_window']:.1f} ms/窗（z'+ν{'+h_err' if 'h_err' in mo else ''}）")
            except Exception as e:
                log(f"  unit {u}: M1 打分失败（{e}）→ 退回 Q+L")
        log(f"  unit {u} ({rec['role']}): {len(wt)} 窗, 装载+Q {time.time()-t0:.1f}s")

    # ---------- 跨机校准（cross 模式）：s 线阈值来自 calib 机组 ----------
    cross_thr_s = None
    if cfg["calib"]["source"] == "cross":
        pool = []
        for u in units:
            if per_unit[u]["role"] == "calib":
                seg = segment_for("s", per_unit[u]["masks"], cfg)
                pool.append(per_unit[u]["scores_det"][seg])
        if pool:
            cross_thr_s = float(np.quantile(np.concatenate(pool), 1 - cfg["calib"]["alpha"]))

    # ---------- 决策层 + 指标 ----------
    alpha = cfg["calib"]["alpha"]
    fus = cfg["fusion"]
    for u in units:
        rec = per_unit[u]
        s_det = rec["scores_det"]
        masks = rec["masks"]
        lab = None
        try:
            lab = L.label_row(labels_df, u)
        except Exception:
            pass

        # 双红线
        seg_s = segment_for("s", masks, cfg)
        thr_s, n_cal_s = fit_threshold(s_det, seg_s, alpha)
        rec["thr_s"], rec["n_cal_s"] = thr_s, n_cal_s
        if cross_thr_s is not None:
            rec["thr_s_cross"] = cross_thr_s
        thr_z = None
        if "zl" in rec:
            try:
                seg_z = segment_for("z", masks, cfg)
                thr_z, _ = fit_threshold(rec["zl"], seg_z, alpha)
            except ValueError:
                thr_z = None
        rec["thr_z"] = thr_z

        # CUSUM（s 序列）
        early = s_det[masks["early_w"]]
        params = fit_params(early, cfg)
        cus = run_cusum(s_det, params)
        rec["cusum_params"], rec["cusum"] = params, cus
        cp_cycle = int(rec["cyc_at"][cus["cp"]]) if cus["cp"] is not None else None

        # 合流与四级
        line_cross = s_det > thr_s
        persist = persist_confirm(line_cross, fus["M"], fus["N"])
        anom = fuse_anomaly(cus["cp"], persist)
        levels = four_levels(line_cross, cus["g"], cus["cp"], cus["cp2"], persist)
        epis = classify_episodes(episodes_from(anom, fus["min_episode"]), rec["rows"],
                                 rec["first_row"],
                                 int(lab.t_s_row) if lab is not None else -1,
                                 int(lab.eol_row) if lab is not None else 10**12)
        rec["levels"] = levels
        rec["attribution"] = attribute_channels(rec["per_ch"], anom, tgt_names)

        # 指标（ADR-0001 三口径 AUC + FAR 协议 + onset 双指标）
        if lab is not None and int(lab.t_s_row) >= 0:
            rec.update(M.auc_bundle(s_det, rec["rows_global"], int(lab.t_s_row), int(lab.eol_row),
                                    cfg["eval"]["roll_win"], cfg["eval"]["late_frac"],
                                    rec["cyc_at"], int(lab.t_s_cycle)))
            if "zl" in rec:
                lb = M.auc_bundle(rec["zl"], rec["rows_global"], int(lab.t_s_row), int(lab.eol_row),
                                  cfg["eval"]["roll_win"], cfg["eval"]["late_frac"])
                rec["l_auc_roll_late"] = lb["auc_roll_late"]
                rec["l_auc_win_full"] = lb["auc_win_full"]
        rec.update(epis)
        rec["onset"] = M.onset_metrics(cp_cycle, int(lab.t_s_cycle) if lab is not None else None,
                                       cfg["eval"]["onset_cycle"])
        f1, n1 = M.far_rate(s_det, thr_s, masks["post_warmup_qh"])
        f2, n2 = M.far_rate(s_det, thr_s, masks["first_n_cycles"])
        f3 = M.far_rate(s_det, rec.get("thr_s_cross", thr_s), masks["first_n_cycles"])[0] \
            if cross_thr_s is not None else float("nan")
        f4, n4 = M.far_rate(s_det, thr_s, masks["pre_t_s_early_deg"])
        rec.update(far_post_warmup_qh=f1, n_post_warmup_qh=n1, far_first3_insample=f2, n_first3=n2,
                   far_first3_cross=f3, early_deg_rate=f4, n_early_deg=n4)

    # ---------- 汇总与门 ----------
    summary = summarize_units(per_unit, cfg, labels_ok=labels_ok, ms_per_window=ms_l)
    checks = gate_check(summary, cfg)
    per_unit_out = {u: {k: v for k, v in r.items()
                        if not isinstance(v, np.ndarray) and k not in ("masks", "cusum", "rows", "rows_global", "cyc_at")}
                    for u, r in per_unit.items()}
    extras = dict(data_crc=_data_crc_short(cfg), n_units=len(units),
                  cusum_k_nonpositive={str(u): bool(per_unit[u]["cusum_params"]["k_nonpositive"]) for u in units})
    report_path, verdict = write_report(run_dir, cfg, run_id, per_unit_out, summary, checks, extras)
    log("== 汇总 ==")
    log(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in summary.items()}, ensure_ascii=False, default=str))
    log(f"== 门: {checks} → {verdict} ==")
    log(f"报告: {report_path}")

    if cfg["run"]["append_ledger"]:
        append_ledger(cfg, run_id, verdict, checks, run_dir, extras, ledger_issue)
    return per_unit, summary, checks, verdict, run_dir


def append_ledger(cfg, run_id, verdict, checks, run_dir, extras, issue=""):
    led = cfg["run"]["ledger"]
    gates = ",".join(k.split("_")[0] + ("✓" if v else "✗") for k, v in checks.items())
    row = "| {rid} | {date} | {commit} | `{cfgp}` | {crc} | {gates} | {verdict} | `{art}` | {issue} |".format(
        rid=run_id, date=time.strftime("%Y-%m-%d"), commit=cfg["_meta"]["commit"],
        cfgp=os.path.relpath(cfg["_meta"].get("config_path") or "-", os.getcwd()),
        crc=extras.get("data_crc", "-"), gates=gates, verdict=verdict,
        art=os.path.join(run_dir, "metrics.json").replace("\\", "/"), issue=issue or "-")
    os.makedirs(os.path.dirname(led) or ".", exist_ok=True)
    with open(led, "a", encoding="utf-8") as f:
        f.write(row + "\n")
    log(f"账本已追加: {led}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tsfm_acpe.run")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--stage", default="all", choices=["all", "q", "l", "decision", "eval"])
    ap.add_argument("--skip-l", action="store_true")
    ap.add_argument("--ledger", action="store_true", help="追加账本行到 results/EXPERIMENTS.md")
    ap.add_argument("--issue", default="", help="关联 issue 号（账本行用）")
    ap.add_argument("-o", "--override", action="append", default=[], metavar="DOT.PATH=VALUE",
                    help="配置覆盖，可多次；值按 YAML 解析")
    args = ap.parse_args(argv)

    import yaml
    ov = {}
    for item in args.override:
        k, v = item.split("=", 1)
        ov[k] = yaml.safe_load(v)
    cfg = load_config(args.config, ov)
    if args.ledger:
        cfg["run"]["append_ledger"] = True
    run_pipeline(cfg, run_id=args.run_id, stage=args.stage, skip_l=args.skip_l, ledger_issue=args.issue)


if __name__ == "__main__":
    main()
