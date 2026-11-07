# -*- coding: utf-8 -*-
"""
Pilot v2：双支路惊讶分
  支路L（局部预测）：Chronos-2 零样本一步分位数预测 → 区间宽度归一化惊讶分（抓突发异常）
  支路B（健康基线）：准健康段训练 "工况→通道正常值区间" 头（输入仅 W 及其窗口统计，不接触 X）
                    → 实测偏离"同工况健康应有值"的程度（抓渐变退化）
  融合：各自共形校准(α/2)后 comb = max(zl/Ql, zb/Qb)；>1 即候选报警
门：G5 标签官方一致 | G1 comb 判别力 | G1b 基线支路 AUC > 局部支路 | G2 holdout FAR≤α | G3 test 检出≥2/3 | G4 延迟
"""
import argparse, json, os, sys, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import pilot_run as P

TRAIN = [2, 5, 10]
REPORT = []


def log(s):
    print(s, flush=True)
    REPORT.append(s)


def qh_mask(u, ud, lab, split):
    cyc = ud["A"][:, 1].astype(int)
    hs = ud["A"][:, 3]
    deg = np.array(lab[u].deg_cols, dtype=int)
    with h5py.File(P.DATA_H5, "r") as f:
        T = f[f"T_{split}"][:]
        Aall = f[f"A_{split}"][:]
    rows_u = np.where(Aall[:, 0] == u)[0]
    Tu = T[rows_u]
    col = Tu[:, deg].min(axis=1) if len(deg) else Tu.min(axis=1)
    cm = pd.Series(col).groupby(cyc).mean()
    good = set(cm[cm.values > -0.001].index.tolist())
    return np.array([hs[i] == 1 and cyc[i] in good for i in range(len(cyc))])


def feats_at(W, rows, win=90):
    F = np.empty((len(rows), 12), dtype=np.float32)
    for i, r in enumerate(rows):
        a = max(0, r - win + 1)
        w = W[a:r + 1]
        F[i, :4] = W[r]
        F[i, 4:8] = w.mean(axis=0)
        F[i, 8:12] = w.std(axis=0)
    return F


class QHead(nn.Module):
    def __init__(self, din=12, nch=14, nq=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, nch * nq))
        self.nch, self.nq = nch, nq

    def forward(self, x):
        return self.net(x).view(-1, self.nch, self.nq)


def pinball(pred, target, ql):
    t = target.unsqueeze(-1)
    e = t - pred
    q = torch.tensor(ql, device=pred.device, dtype=pred.dtype).view(1, 1, -1)
    return torch.where(e >= 0, q * e, (q - 1) * e).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--blockstride", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.01)
    args = ap.parse_args()
    P.DATA_H5 = args.h5
    P.OUT_DIR = args.out
    os.makedirs(args.out, exist_ok=True)
    alpha = args.alpha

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
        ud["qh_mask"] = qh_mask(u, ud, lab, P.unit_split_of(u))
        ud_map[u], wins[u] = ud, wt

    # ---- 支路 L：局部预测打分 ----
    log("== 支路L 局部预测打分 ==")
    t0 = time.time()
    q0 = P.batch_predict(pipe, ud_map[20], wins[20][:100], tgt_names, cov_names)
    dt_ms = (time.time() - t0) / 100 * 1000
    log(f"  单窗 {dt_ms:.0f} ms, 形状 {q0.shape}")
    # ch_std（支路B残差归一用不到，支路L自归一）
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
        log(f"  unit {u}: {len(wt)} 窗 {time.time()-t0:.0f}s")

    # ---- 支路 B：健康基线头 ----
    log("== 支路B 训练健康基线头（仅 W 特征 → 14 通道分位数）==")
    FX, FY = [], []
    for u in TRAIN:
        ud = P.load_unit("dev", u)
        qm = qh_mask(u, ud, lab, "dev")
        idx = np.where(qm)[0][::30]
        idx = idx[idx >= P.W]
        FX.append(feats_at(ud["W"], idx))
        FY.append(ud["X"][idx])
    FX, FY = np.concatenate(FX), np.concatenate(FY)
    mu, sd = FX.mean(0), FX.std(0) + 1e-6
    log(f"  训练样本 {len(FX)}（units {TRAIN} 准健康行, 每30行取1）")
    Xt = torch.tensor((FX - mu) / sd, device="cuda")
    Yt = torch.tensor(FY, device="cuda")
    head = QHead().cuda()
    opt = torch.optim.Adam(head.parameters(), 1e-3)
    for ep in range(25):
        perm = torch.randperm(len(Xt), device="cuda")
        tot = 0.0
        for i in range(0, len(Xt), 8192):
            b = perm[i:i + 8192]
            opt.zero_grad()
            loss = pinball(head(Xt[b]), Yt[b], P.QUANTILES)
            loss.backward()
            opt.step()
            tot += loss.item()
        if ep % 8 == 0:
            log(f"  epoch {ep}: pinball {tot:.1f}")

    def base_scores(u):
        ud = ud_map[u]
        rows = scores[u]["rows"]
        F = torch.tensor((feats_at(ud["W"], rows) - mu) / sd, device="cuda")
        with torch.no_grad():
            q = head(F).cpu().numpy()  # (B,14,3)
        qlo, qhi = q[:, :, 0], q[:, :, 2]
        x = ud["X"][rows]
        sb = np.maximum(np.maximum(qlo - x, 0.0), x - qhi) / (qhi - qlo + 1e-8)
        zb_pt = P.window_agg(sb)
        zb = np.maximum.reduce([zb_pt, np.roll(zb_pt, 1), np.roll(zb_pt, 2)])
        zb[:2] = zb_pt[:2]
        return zb

    log("== 支路B 打分 ==")
    for u in UNITS:
        scores[u]["zb"] = base_scores(u)

    # ---- 校准（α/2 每支路，块抽样）----
    log(f"== 共形校准（α={alpha}, 每支路 α/2, 块抽样步长 {args.blockstride} 窗）==")
    zl_c, zb_c = [], []
    for u in P.CALIB:
        ud = ud_map[u]
        s = scores[u]
        qh = ud["qh_mask"][s["rows"]]
        zl_c.append(s["zl"][qh])
        zb_c.append(s["zb"][qh])
    zl_c, zb_c = np.concatenate(zl_c), np.concatenate(zb_c)
    Ql = np.quantile(zl_c[::args.blockstride], 1 - alpha / 2)
    Qb = np.quantile(zb_c[::args.blockstride], 1 - alpha / 2)
    log(f"  Ql={Ql:.4f} Qb={Qb:.4f} (校准窗 {len(zl_c)}, 块抽样后 {len(zl_c[::args.blockstride])})")

    for u in UNITS:
        scores[u]["comb"] = np.maximum(scores[u]["zl"] / Ql, scores[u]["zb"] / Qb)

    # ---- G1 判别力 ----
    log("== G1/G1b 判别力（全局行坐标）==")
    auc = {"comb": {}, "zl": {}, "zb": {}}
    for u in P.HOLD + P.TEST:
        r = lab[u]
        fr = ud_map[u]["first_row"]
        rows = scores[u]["rows"] + fr
        y = rows >= r.t_s_row
        y_late = rows >= (r.t_s_row + 0.5 * (r.eol_row - r.t_s_row))

        def _a(yy, ss):
            return float(roc_auc_score(yy, ss)) if len(np.unique(yy)) > 1 else float("nan")
        for k in auc:
            auc[k][u] = (_a(y, scores[u][k if k != "comb" else "comb"]),
                         _a(y_late, scores[u][k]))
        log(f"  unit {u}: comb 全/后={auc['comb'][u][0]:.3f}/{auc['comb'][u][1]:.3f} | "
            f"基线支路={auc['zb'][u][0]:.3f}/{auc['zb'][u][1]:.3f} | 局部支路={auc['zl'][u][0]:.3f}/{auc['zl'][u][1]:.3f}")
    m = lambda d, i: np.nanmean([v[i] for v in d.values()])
    g1 = (m(auc["comb"], 0) >= 0.7) or (m(auc["comb"], 1) >= 0.8)
    g1b = m(auc["zb"], 0) > m(auc["zl"], 0)

    # ---- G2 holdout FAR ----
    u = P.HOLD[0]
    qh = ud_map[u]["qh_mask"][scores[u]["rows"]]
    far = float((scores[u]["comb"][qh] > 1).mean())
    g2 = far <= alpha
    log(f"== G2 holdout 准健康 FAR(comb) = {far:.4f} (目标 ≤{alpha}) {'✅' if g2 else '❌'}")

    # ---- G3 事件级 ----
    log("== G3 test 事件级（comb>1, 持续≥2窗）==")
    det, delays, fars = [], [], []
    for u in P.TEST:
        r = lab[u]
        fr = ud_map[u]["first_row"]
        s = scores[u]
        al = s["comb"] > 1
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
        log(f"  unit {u}: 检出={'✅' if hit else '❌'} episodes={len(re_)} 准健康误报={len(false_)} 延迟行={d}")
    g3 = sum(det) >= 2

    # ---- G4 ----
    g4 = dt_ms <= 200

    # ---- P7 CUSUM 参考 ----
    zc = scores[11]["comb"]
    mu0, sd0 = zl_c.mean(), zl_c.std()
    comb_cal = np.maximum(zl_c / Ql, zb_c / Qb)
    mu0, sd0 = comb_cal.mean(), comb_cal.std()
    k_, h_ = 0.5 * sd0, 4 * sd0
    g, cp = 0.0, None
    for i, z in enumerate(zc):
        g = max(0.0, g + z - mu0 - k_)
        if g > h_:
            cp = i
            break
    cp_cyc = int(ud_map[11]["cyc"][scores[11]["rows"][cp]]) if cp is not None else None
    log(f"== P7 CUSUM(comb) unit11 变点 cycle={cp_cyc} vs t_s(0-based)=18 ==")

    gates = dict(G5_labels=bool(gok), G1_auc=bool(g1), G1b_base_gt_local=bool(g1b),
                 G2_far=bool(g2), G3_events=bool(g3), G4_latency=bool(g4))
    verdict = "GO" if all([gok, g1, g2, g3, g4]) else ("GO-with-conditions" if (gok and g3 and g4 and g2) else "NO-GO")
    log("")
    log(f"== 门汇总: {json.dumps(gates, ensure_ascii=False)} ==")
    log(f"== 决策: {verdict} ==")
    res = dict(gates=gates, verdict=verdict, ms_per_window=dt_ms, Ql=float(Ql), Qb=float(Qb),
               far_holdout=far, auc=auc, delays_rows=delays, far_episodes=fars, cusum_cp_cycle=cp_cyc)
    with open(os.path.join(args.out, "pilot_v2_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(args.out, "pilot_v2_report.md"), "w", encoding="utf-8") as f:
        f.write("# Pilot v2 报告（双支路）\n\n```\n" + "\n".join(REPORT) + "\n```\n")
    log("报告: " + os.path.join(args.out, "pilot_v2_report.md"))


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
