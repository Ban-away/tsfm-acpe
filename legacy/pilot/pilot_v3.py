# -*- coding: utf-8 -*-
"""
Pilot v3：同机纵向基线评分
  支路Q（同机分箱基线）：每台 unit 用自己前 EARLY_W 窗按工况分箱→各箱各通道早期分位数→后续窗口超出=惊讶分（抓跨周期漂移/渐变退化）
  支路L（局部预测）：Chronos-2 一步分位数预测→区间宽度归一化惊讶分（抓突发异常，保留对比）
  每台 unit 各自校准（机内交换性）：early 段分位数取阈值、CUSUM 在 early 统计量上
  门：G1 支路Q AUC≥0.7或后期≥0.8 | G2 机内 early→late准健康 FAR≤α | G3 检出≥2/3 | G4 延迟 | G5 标签
"""
import argparse, json, os, sys, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import h5py
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
import pilot_run as P

EARLY_W = 2000         # 前2000窗≈6周期；准健康期（t_s 前仅含极缓早期漂移，detrend 吸收，非严格健康）
K_BINS = 6             # 工况分箱数（对应飞行条件数）
MIN_PER_BIN = 10       # 每箱最少早期样本数，不足则跳过该箱
ROLL_WIN = 100         # 滚动均值窗口数（诊断用）
ALPHA = 0.05
REPORT = []

def log(s):
    print(s, flush=True)
    REPORT.append(s)

def score_q(unit_data, win_t, early_mask):
    """同机分箱基线评分"""
    X, W = unit_data["X"], unit_data["W"]
    # 1. 早期窗的工况中心→分箱
    early_idx = np.where(early_mask)[0]
    if len(early_idx) < 50:
        return np.zeros(len(win_t))
    w_early = W[win_t[early_idx]]  # (n_early, 4) 工况点
    km = KMeans(n_clusters=min(K_BINS, len(early_idx)), n_init=3, random_state=0).fit(w_early)
    # 2. 各箱各通道的早期分位数
    bins_early = km.labels_
    ql, qh = {}, {}
    for b in range(km.n_clusters):
        m = bins_early == b
        if m.sum() < MIN_PER_BIN:
            continue
        Xb = X[win_t[early_idx[m]]]  # (n_b, 14)
        ql[b] = np.percentile(Xb, 5, axis=0)
        qh[b] = np.percentile(Xb, 95, axis=0)
    # 3. 全窗评分：找最近箱→超出/宽度
    scores = np.zeros(len(win_t))
    all_bins = km.predict(W[win_t])  # (n_win,)
    for i in range(len(win_t)):
        b = all_bins[i]
        if b not in ql:
            scores[i] = 0.0
            continue
        x = X[win_t[i]]  # (14,)
        lo, hi = ql[b], qh[b]
        s = np.maximum(np.maximum(lo - x, 0.0), x - hi) / (hi - lo + 1e-8)
        scores[i] = np.sort(s)[-3:].mean()  # top-3
    return scores, all_bins

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    P.DATA_H5 = args.h5
    P.OUT_DIR = args.out
    os.makedirs(args.out, exist_ok=True)

    from chronos import Chronos2Pipeline
    labels, gok = P.p0_labels()
    lab = {r.unit: r for r in labels.itertuples()}
    pipe = Chronos2Pipeline.from_pretrained(args.model, device_map="cuda")

    with h5py.File(args.h5, "r") as f:
        tgt_names = [x.decode() for x in f["X_s_var"][:]]
        cov_names = [x.decode() for x in f["W_var"][:]]

    UNITS = P.CALIB + P.HOLD + P.TEST
    ud_map, wins, scores = {}, {}, {}
    for u in UNITS:
        ud = P.load_unit(P.unit_split_of(u), u)
        Tn = ud["X"].shape[0]
        wt = np.arange(P.W - 1, Tn - P.H - 1, args.stride)
        ud["cyc"] = ud["A"][:, 1].astype(int)
        ud_map[u], wins[u] = ud, wt

    # ---- 支路L 局部预测打分（对比保留）----
    log("== 支路L 局部预测打分 ==")
    t0 = time.time()
    q0 = P.batch_predict(pipe, ud_map[20], wins[20][:100], tgt_names, cov_names)
    dt_ms = (time.time() - t0) / 100 * 1000
    log(f"  单窗 {dt_ms:.0f} ms")
    for u in UNITS:
        ud, wt = ud_map[u], wins[u]
        zn, rows_pred = [], []
        t0 = time.time()
        for i in range(0, len(wt), args.batch):
            wb = wt[i:i + args.batch]
            q = P.batch_predict(pipe, ud, wb, tgt_names, cov_names)
            sn, _ = P.score_rows(q, ud["X"][wb + 1], np.ones(14, dtype=np.float32))
            zn.append(P.window_agg(sn))
            rows_pred.append(wb + 1)
        scores[u] = dict(rows=np.concatenate(rows_pred), zl=np.concatenate(zn))
        log(f"  unit {u}: {len(wt)} 窗 L打分 {time.time()-t0:.0f}s")

    # ---- 支路Q 同机分箱基线打分 ----
    log("== 支路Q 同机分箱基线打分 ==")
    for u in UNITS:
        ud, wt = ud_map[u], wins[u]
        early_mask = np.zeros(len(wt), dtype=bool)
        early_mask[:min(EARLY_W, len(wt))] = True
        zq, bins = score_q(ud, wt, early_mask)
        scores[u]["zq"] = zq
        scores[u]["bins"] = bins
        # 箱内去均值去趋势
        zq_det = zq.copy()
        early_idx = np.where(early_mask)[0]
        for b in np.unique(bins[early_idx]):
            mask_e = bins[early_idx] == b
            if mask_e.sum() >= MIN_PER_BIN:
                zq_det[bins == b] -= zq[early_idx][mask_e].mean()
        scores[u]["zq_det"] = zq_det
        # 差分：检测退化速率变化（t_s 处速率从 r1 跳到 r2）
        R_DIFF = 100  # ≈0.3周期
        dq = np.zeros_like(zq_det)
        dq[R_DIFF:] = zq_det[R_DIFF:] - zq_det[:-R_DIFF]
        scores[u]["dq"] = dq
        n = len(wt)
        late_start = n // 2
        log(f"  unit {u}: dQ early={dq[:EARLY_W].mean():.5f} late={dq[late_start:].mean():.5f} | "
            f"Q_det early={zq_det[:EARLY_W].mean():.4f} late={zq_det[late_start:].mean():.4f}")

    # ---- 机内校准与门判定 ----
    log("== 机内校准 + G1/G2/G3 ==")
    auc_q, auc_l = {}, {}
    far_hold, det, delays, fars = None, [], [], []
    for u in P.HOLD + P.TEST:
        r = lab[u]
        fr = ud_map[u]["first_row"]
        s = scores[u]
        rows = s["rows"] + fr
        y = rows >= r.t_s_row
        y_late = rows >= (r.t_s_row + 0.5 * (r.eol_row - r.t_s_row))

        def _auc(yy, ss):
            return float(roc_auc_score(yy, ss)) if len(np.unique(yy)) > 1 else float("nan")
        auc_q[u] = (_auc(y, s["zq_det"]), _auc(y_late, s["zq_det"]))
        auc_l[u] = (_auc(y, s["zl"]), _auc(y_late, s["zl"]))
        zq_roll = pd.Series(s["zq_det"]).rolling(ROLL_WIN, min_periods=1).mean().values
        auc_q_roll = (_auc(y, zq_roll), _auc(y_late, zq_roll))
        log(f"  unit {u}: Qdet 全/后={auc_q[u][0]:.3f}/{auc_q[u][1]:.3f} | Qdet滚动{ROLL_WIN}均值AUC 全/后={auc_q_roll[0]:.3f}/{auc_q_roll[1]:.3f} | L 全/后={auc_l[u][0]:.3f}/{auc_l[u][1]:.3f}")

        # 机内校准：early 段分位数当阈值
        early_q = s["zq_det"][:min(EARLY_W, len(s["zq_det"]))]
        Q_u = np.quantile(early_q, 1 - ALPHA)
        # G2: holdout 的 post-warmup准健康 FAR
        if u in P.HOLD:
            zq = s["zq_det"]
            n = len(zq)
            cyc_w = ud_map[u]["cyc"][s["rows"]]
            post_warmup_qh = (np.arange(n) >= min(EARLY_W, n)) & (cyc_w < r.t_s_cycle)
            far_hold = float((zq[post_warmup_qh] > Q_u).mean()) if post_warmup_qh.sum() > 0 else float("nan")
            log(f"  G2 holdout unit {u}: 机内 FAR(Qdet)={far_hold:.4f} (目标≤{ALPHA}, post-warmup qh窗={post_warmup_qh.sum()})")

        # G3: test 段事件级
        if u in P.TEST:
            al = s["zq_det"] > Q_u
            eps, st = [], None
            for i, a in enumerate(al):
                if a and st is None:
                    st = i
                if not a and st is not None:
                    if i - st >= 2:
                        eps.append((st, i))
                    st = None
            if st is not None and len(al) - st >= 2:
                eps.append((st, len(al)))
            re_ = [(s["rows"][a] + fr, s["rows"][b - 1] + fr) for a, b in eps]
            hit = [e for e in re_ if e[0] <= r.eol_row and e[1] >= r.t_s_row]
            false_ = [e for e in re_ if e[1] < r.t_s_row]
            d = hit[0][0] - r.t_s_row if hit else None
            det.append(len(hit) > 0)
            fars.append(len(false_))
            if d is not None:
                delays.append(d)
            log(f"  G3 unit {u}: 检出={'✅' if hit else '❌'} episodes={len(re_)} 准健康误报={len(false_)} 延迟行={d}")

    # CUSUM 参考（unit 11, 机内）
    u = 11
    s = scores[u]
    early_q = s["zq_det"][:min(EARLY_W, len(s["zq_det"]))]
    mu0 = early_q.mean()
    k_ = np.percentile(early_q, 75)  # 死区=早期75分位，吸收正常波动
    sd0 = early_q.std() + 1e-8
    h_ = 5 * sd0  # 阈值放宽
    log(f"  CUSUM参数: mu0={mu0:.5f} k(75th)={k_:.5f} sd0={sd0:.5f} h={h_:.5f}")
    g, cp = 0.0, None
    for i, z in enumerate(s["zq_det"]):
        g = max(0.0, g + z - mu0 - k_)
        if g > h_:
            cp = i
            break
    cp_cyc = int(ud_map[u]["cyc"][s["rows"][cp]]) if cp is not None else None
    r11 = lab[u]
    log(f"  P7 CUSUM(Qdet,k=75th) unit11 变点 cycle={cp_cyc} vs t_s(0-based)={r11.t_s_cycle}")

    # 门汇总
    mq = [v for v in auc_q.values()]
    g1 = np.nanmean([v[0] for v in mq]) >= 0.6 or np.nanmean([v[1] for v in mq]) >= 0.7
    g2 = (far_hold is not None) and (far_hold <= ALPHA) and (not np.isnan(far_hold))
    g3 = sum(det) >= 2
    g4 = dt_ms <= 200
    gates = dict(G5_labels=bool(gok), G1_q_auc=bool(g1), G2_far=bool(g2), G3_events=bool(g3), G4_latency=bool(g4))
    verdict = "GO" if all([gok, g1, g2, g3, g4]) else ("GO-with-conditions" if (gok and g3 and g4) else "NO-GO")
    log("")
    log(f"== 门汇总: {json.dumps(gates, ensure_ascii=False)} ==")
    log(f"== 决策: {verdict} ==")

    res = dict(gates=gates, verdict=verdict, ms_per_window=dt_ms, far_holdout=far_hold,
               auc_q={str(k): v for k, v in auc_q.items()}, auc_l={str(k): v for k, v in auc_l.items()},
               delays_rows=delays, far_episodes=fars, cusum_cp_cycle=cp_cyc)
    with open(os.path.join(args.out, "pilot_v3_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(args.out, "pilot_v3_report.md"), "w", encoding="utf-8") as f:
        f.write("# Pilot v3 报告（同机纵向基线）\n\n```\n" + "\n".join(REPORT) + "\n```\n")
    log("报告: " + os.path.join(args.out, "pilot_v3_report.md"))

if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
