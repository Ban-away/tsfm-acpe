# -*- coding: utf-8 -*-
"""
TSFM-ACPE 阶段 0.5 Pilot 验证（Go/No-Go 门）
- 数据：N-CMAPSS DS02；calib={16,18} holdout={20} test={11,14,15}
- 模型：Chronos-2 零样本（M0），不训练任何参数
- 产出：pilot_out/pilot_report.md + pilot_results.json
用法：
  python pilot_run.py                # 全量 pilot（约 1-2 小时，视 GPU）
  python pilot_run.py --smoke        # 冒烟模式（每 unit 限 2000 窗，约 10 分钟）
  python pilot_run.py --stride 60    # 减半窗数加速
"""
import argparse, json, os, sys, time, io, traceback
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd

DATA_H5 = r"D:\Development\paper\data\N-CMAPSS\data_set\N-CMAPSS_DS02-006.h5"
OUT_DIR = r"D:\Development\paper\code\pilot_out"
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 90, 1
QUANTILES = [0.05, 0.5, 0.95]
ALPHA = 0.01
TOPK = 3
CALIB, HOLD, TEST = [16, 18], [20], [11, 14, 15]
ALL_UNITS = CALIB + HOLD + TEST
BLOCKSTRIDE = 10
OFFICIAL_TS = {2: 17, 5: 17, 10: 17, 16: 16, 18: 17, 20: 17, 11: 19, 14: 36, 15: 24}
REPORT = []


def log(s):
    print(s, flush=True)
    REPORT.append(s)


# ---------------- P0 标签 ----------------
def p0_labels():
    import h5py
    log("== P0 标签提取与官方表核对 ==")
    rows = []
    with h5py.File(DATA_H5, "r") as f:
        for split in ["dev", "test"]:
            A, T = f[f"A_{split}"][:], f[f"T_{split}"][:]
            for u in np.unique(A[:, 0]).astype(int):
                m = A[:, 0] == u
                Au, Tu = A[m], T[m]
                cyc, hs = Au[:, 1].astype(int), Au[:, 3]
                hs_c = pd.Series(hs).groupby(cyc).mean()
                tmin_c = pd.Series(Tu.min(axis=1)).groupby(cyc).mean()
                t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else -1
                t_thr = int(np.argmax(tmin_c.values < -0.005)) if (tmin_c.values < -0.005).any() else -1
                first_row = int(np.argmax(m))
                t_s_row = first_row + int(np.argmax(cyc == t_s)) if t_s >= 0 else -1
                eol_row = first_row + len(cyc) - 1
                rows.append(dict(unit=u, split=split, t_s_cycle=t_s, t_s_official=t_s + 1, t_s_row=t_s_row,
                                 eol_cycle=int(cyc.max()), eol_row=eol_row,
                                 t_thr_cycle=t_thr, n_rows=int(m.sum()),
                                 deg_cols=sorted(set(np.where(Tu < -1e-6)[1].tolist()))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "labels.csv"), index=False)
    ok = all(r.t_s_official == OFFICIAL_TS[r.unit] for r in df.itertuples())
    log(f"  t_s 与官方表5一致: {'✅ 全部一致' if ok else '❌ 不一致: ' + str([(r.unit, r.t_s_cycle) for r in df.itertuples() if r.t_s_cycle != OFFICIAL_TS[r.unit]])}")
    return df, ok


# ---------------- 数据装载 ----------------
def load_unit(split, u):
    import h5py
    with h5py.File(DATA_H5, "r") as f:
        A, X, Wm = f[f"A_{split}"][:], f[f"X_s_{split}"][:], f[f"W_{split}"][:]
    m = A[:, 0] == u
    return dict(A=A[m].astype(np.float64), X=X[m].astype(np.float32), W=Wm.astype(np.float32)[m],
                first_row=int(np.argmax(m)))


def unit_split_of(u):
    return "dev" if u in (2, 5, 10, 16, 18, 20) else "test"


# ---------------- P2/P2b 冒烟与探针 ----------------
def p2_smoke(pipe, unit_data, win_t, tgt_names, cov_names):
    log("== P2 冒烟：100 窗推理计时 + 形状断言 ==")
    t0 = time.time()
    q = batch_predict(pipe, unit_data, win_t[:100], tgt_names, cov_names)
    dt = (time.time() - t0) / 100 * 1000
    log(f"  输出形状: {q.shape}（期望 (100, 14, {H}, 3)）  单窗 {dt:.0f} ms")
    assert q.shape[0] == 100 and q.shape[1] == 14
    return dt, q.shape


def p2b_probe(pipe):
    log("== P2b 嵌入提取接口探针（M1 风险前置）==")
    result = {"feasible": False, "method": None, "note": ""}
    model = getattr(pipe, "model", None) or getattr(pipe, "_model", None)
    if model is None:
        result["note"] = "pipeline 无 .model 属性；需源码级钩子"
    else:
        try:
            enc = getattr(model, "encoder", None)
            result["method"] = f"model={type(model).__name__}, encoder={'有' if enc is not None else '无'}"
            import torch
            ok_hook = enc is not None and isinstance(enc, torch.nn.Module)
            result["feasible"] = ok_hook
            result["note"] = ("可用 forward hook 取 encoder 末层隐藏态" if ok_hook
                              else "encoder 非 nn.Module，需进一步读源码")
        except Exception as e:
            result["note"] = f"探针异常: {e}"
    log(f"  结论: feasible={result['feasible']} method={result['method']} note={result['note']}")
    return result


# ---------------- 预测与评分 ----------------
def make_context_df(unit_data, win_t, tgt_names, cov_names):
    X, Wm = unit_data["X"], unit_data["W"]
    frames = []
    for i, t in enumerate(win_t):
        sl = slice(t - W + 1, t + 1)
        d = pd.DataFrame(X[sl], columns=tgt_names)
        for j, c in enumerate(cov_names):
            d[c] = Wm[sl, j]
        d.insert(0, "item_id", i)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def extract_quantiles(out, B, n_tgt, ql, tgt_names=None):
    """把 predict_quantiles 的输出规整为 (B, n_tgt, H, n_q)，通道顺序与 tgt_names 一致"""
    import torch
    if isinstance(out, (torch.Tensor,)):
        out = out.detach().cpu().numpy()
    if isinstance(out, np.ndarray):
        return out.reshape(B, n_tgt, H, len(ql)) if out.size == B * n_tgt * H * len(ql) else out
    if isinstance(out, pd.DataFrame):
        cols = set(out.columns)
        if "target_name" in cols and tgt_names is not None:
            out = out.copy()
            out["target_name"] = pd.Categorical(out["target_name"], categories=tgt_names, ordered=True)
            out = out.sort_values(["item_id", "target_name", "quantile_level"] if "quantile_level" in cols
                                  else ["item_id", "target_name"])
        if {"item_id", "target_name", "quantile_level"} <= cols:  # long-form
            o = out.sort_values(["item_id", "target_name", "quantile_level"]) if tgt_names is None else out
            vcol = "value" if "value" in cols else [c for c in out.columns if c not in ("item_id", "timestamp", "target_name", "quantile_level")][0]
            arr = o[vcol].to_numpy(dtype=np.float32)
        else:  # wide-form：分位数作为列
            qcols = [c for c in out.columns if str(c).replace("q_", "") in [str(x) for x in ql]] or \
                    [c for c in out.columns if c not in ("item_id", "timestamp", "target_name")]
            arr = out[qcols].to_numpy(dtype=np.float32)
        assert arr.size == B * n_tgt * H * len(ql), f"DataFrame 规整失败: {arr.shape}"
        return arr.reshape(B, n_tgt, H, len(ql))
    raise TypeError(f"无法解析 predict_quantiles 输出类型 {type(out)}；请查看 pilot_out/raw_out_sample.txt 调整 extract_quantiles")


def batch_predict(pipe, unit_data, win_t, tgt_names, cov_names):
    """Chronos-2 list-of-dicts 契约：target (C,T)；past_covariates 为 name→(T,) 字典。返回 (B,14,H,n_q) ndarray。"""
    import torch as _torch
    X, Wm = unit_data["X"], unit_data["W"]
    inputs = []
    for t in win_t:
        sl = slice(t - W + 1, t + 1)
        inputs.append({
            "target": X[sl].T.astype(np.float32),
            "past_covariates": {c: Wm[sl, j].astype(np.float32) for j, c in enumerate(cov_names)},
        })
    quantiles, mean = pipe.predict_quantiles(inputs, prediction_length=H, quantile_levels=QUANTILES, batch_size=64)
    q = np.stack([x.detach().cpu().numpy() if isinstance(x, _torch.Tensor) else np.asarray(x) for x in quantiles])
    return q


def score_rows(q, x_next, ch_std):
    """q:(B,14,H,3) -> 预测行 r 的分数 (B,14) 归一化 + (B,14) 残差"""
    qlo, q50, qhi = q[:, :, 0, 0], q[:, :, 0, 1], q[:, :, 0, 2]
    s_norm = np.maximum(np.maximum(qlo - x_next, 0.0), x_next - qhi) / (qhi - qlo + 1e-8)
    s_res = np.abs(x_next - q50) / (ch_std[None, :] + 1e-8)
    return s_norm, s_res


def window_agg(s):
    idx = np.argsort(s, axis=1)[:, -TOPK:]
    return np.take_along_axis(s, idx, axis=1).mean(axis=1)


# ---------------- 主流程 ----------------
def main():
    global DATA_H5, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--h5", type=str, default=DATA_H5)
    ap.add_argument("--out", type=str, default=OUT_DIR)
    ap.add_argument("--model", type=str, default="amazon/chronos-2")
    ap.add_argument("--blockstride", type=int, default=10, help="块抽样步长(窗): 默认每10窗取1 (约300s间隔, 缓解自相关)")
    args = ap.parse_args()
    stride = args.stride
    global BLOCKSTRIDE
    BLOCKSTRIDE = args.blockstride
    DATA_H5 = args.h5
    OUT_DIR = args.out
    os.makedirs(OUT_DIR, exist_ok=True)

    import h5py
    with h5py.File(DATA_H5, "r") as f:
        tgt_names = [x.decode() for x in f["X_s_var"][:]]
        cov_names = [x.decode() for x in f["W_var"][:]]

    labels, g5 = p0_labels()
    lab = {r.unit: r for r in labels.itertuples()}

    from chronos import Chronos2Pipeline
    log("== 加载 Chronos-2 ==")
    pipe = Chronos2Pipeline.from_pretrained(args.model, device_map="cuda")

    units_data, wins, scores = {}, {}, {}
    for u in ALL_UNITS:
        ud = load_unit(unit_split_of(u), u)
        T = ud["X"].shape[0]
        wt = np.arange(W - 1, T - H - 1, stride)
        if args.smoke:
            wt = wt[:2000]
        units_data[u], wins[u] = ud, wt
    dt_ms, shape = p2_smoke(pipe, units_data[20], wins[20], tgt_names, cov_names)
    probe = p2b_probe(pipe)

    # 通道尺度（calib 准健康统计，供残差分归一化）
    log("== P3 全 unit 打分 ==")
    # 先算 calib 准健康通道 std
    std_acc = []
    for u in CALIB:
        ud = units_data[u]
        cyc = ud["A"][:, 1].astype(int)
        hs = ud["A"][:, 3]
        tmin_c = pd.Series(ud["A"][:, 3] * 0).groupby(cyc).mean()  # placeholder
        # 准健康行掩码：hs==1 且 该cycle退化列均值>-0.001
        deg = np.array(lab[u].deg_cols, dtype=int)
        Tmat = None
        with h5py.File(DATA_H5, "r") as f:
            Tmat = f[f"T_{unit_split_of(u)}"][:]
        m_all = None
        with h5py.File(DATA_H5, "r") as f:
            A_all = f[f"A_{unit_split_of(u)}"][:]
        first = lab[u].n_rows  # not used
        rows_u = np.where(A_all[:, 0] == u)[0]
        Tu = Tmat[rows_u]
        cyc_mean = pd.Series(Tu[:, deg].min(axis=1) if len(deg) else Tu.min(axis=1)).groupby(cyc).mean()
        good_cyc = set(cyc_mean[cyc_mean.values > -0.001].index.tolist())
        qh_mask = np.array([(hs[i] == 1 and cyc[i] in good_cyc) for i in range(len(cyc))])
        std_acc.append(ud["X"][qh_mask].std(axis=0))
        units_data[u]["qh_mask"] = qh_mask
        units_data[u]["cyc"] = cyc
    ch_std = np.mean(std_acc, axis=0).astype(np.float32)

    for u in ALL_UNITS:
        if u in CALIB and "qh_mask" not in units_data[u]:
            pass
        if "qh_mask" not in units_data[u]:
            ud = units_data[u]
            cyc = ud["A"][:, 1].astype(int)
            hs = ud["A"][:, 3]
            deg = np.array(lab[u].deg_cols, dtype=int)
            with h5py.File(DATA_H5, "r") as f:
                Tmat = f[f"T_{unit_split_of(u)}"][:]
                A_all = f[f"A_{unit_split_of(u)}"][:]
            rows_u = np.where(A_all[:, 0] == u)[0]
            Tu = Tmat[rows_u]
            cyc_mean = pd.Series(Tu[:, deg].min(axis=1) if len(deg) else Tu.min(axis=1)).groupby(cyc).mean()
            good_cyc = set(cyc_mean[cyc_mean.values > -0.001].index.tolist())
            units_data[u]["qh_mask"] = np.array([(hs[i] == 1 and cyc[i] in good_cyc) for i in range(len(cyc))])
            units_data[u]["cyc"] = cyc
        ud, wt = units_data[u], wins[u]
        zn, zr, rows_pred = [], [], []
        t0 = time.time()
        for i in range(0, len(wt), args.batch):
            wb = wt[i:i + args.batch]
            q = batch_predict(pipe, ud, wb, tgt_names, cov_names)
            x_next = ud["X"][wb + 1]
            sn, sr = score_rows(q, x_next, ch_std)
            zn.append(window_agg(sn))
            zr.append(window_agg(sr))
            rows_pred.append(wb + 1)
        scores[u] = dict(rows=np.concatenate(rows_pred),
                         z_norm=np.concatenate(zn), z_res=np.concatenate(zr))
        log(f"  unit {u}: {len(wt)} 窗, {time.time()-t0:.0f}s")

    # ---------------- P4 AUC ----------------
    from sklearn.metrics import roc_auc_score
    log("== P4 评分判别力（G1/G1b）==")
    auc_full, auc_late, auc_res = {}, {}, {}
    for u in HOLD + TEST:
        r = lab[u]
        fr = units_data[u]["first_row"]
        rows = scores[u]["rows"] + fr
        zn, zr = scores[u]["z_norm"], scores[u]["z_res"]
        y = rows >= r.t_s_row
        y_late = rows >= (r.t_s_row + 0.5 * (r.eol_row - r.t_s_row))

        def _auc(yy, ss):
            return float(roc_auc_score(yy, ss)) if len(np.unique(yy)) > 1 else float("nan")
        auc_full[u] = _auc(y, zn)
        auc_late[u] = _auc(y_late, zn)
        auc_res[u] = _auc(y, zr)
        log(f"  unit {u}: AUC全段={auc_full[u]:.3f} AUC后期={auc_late[u]:.3f} AUC残差分={auc_res[u]:.3f}")
    g1 = (np.mean(list(auc_full.values())) >= 0.7) or (np.mean(list(auc_late.values())) >= 0.8)
    g1b = np.mean(list(auc_full.values())) >= np.mean(list(auc_res.values()))

    # ---------------- P5 共形 ----------------
    log("== P5 共形校准与覆盖率（G2，块抽样默认）==")
    cal_scores_block, cal_scores_full = [], []
    for u in CALIB:
        ud = units_data[u]
        s = scores[u]
        cyc_at = ud["cyc"][s["rows"]]
        qh = ud["qh_mask"][s["rows"]]
        zf = s["z_norm"][qh]
        cal_scores_full.append(zf)
        cal_scores_block.append(zf[::BLOCKSTRIDE])
    cal_full = np.concatenate(cal_scores_full)
    cal_blk = np.concatenate(cal_scores_block)
    Q_full, Q_blk = np.quantile(cal_full, 1 - ALPHA), np.quantile(cal_blk, 1 - ALPHA)
    u = HOLD[0]
    ud, s = units_data[u], scores[u]
    qh = ud["qh_mask"][s["rows"]]
    far_full = float((s["z_norm"][qh] > Q_full).mean())
    far_blk = float((s["z_norm"][qh] > Q_blk).mean())
    g2 = abs(far_blk - ALPHA) <= 0.01
    log(f"  holdout 准健康实测误报率: 块抽样={far_blk:.4f} 全量={far_full:.4f} (目标 α={ALPHA})")

    # ---------------- P6 事件级 ----------------
    log("== P6 test 三台事件级（G3）==")
    det, delays, fars = [], [], []
    for u in TEST:
        r = lab[u]
        s = scores[u]
        al = s["z_norm"] > Q_blk
        eps = []
        st = None
        for i, a in enumerate(al):
            if a and st is None:
                st = i
            if not a and st is not None:
                if i - st >= 2:
                    eps.append((st, i))
                st = None
        if st is not None and len(al) - st >= 2:
            eps.append((st, len(al)))
        rows_eps = [(s["rows"][a] + units_data[u]["first_row"], s["rows"][b - 1] + units_data[u]["first_row"]) for a, b in eps]
        hit = [e for e in rows_eps if e[0] <= r.eol_row and e[1] >= r.t_s_row]
        false_ = [e for e in rows_eps if e[1] < r.t_s_row]
        d = hit[0][0] - r.t_s_row if hit else None
        det.append(len(hit) > 0)
        fars.append(len(false_))
        if d is not None:
            delays.append(d)
        log(f"  unit {u}: 检出={'✅' if hit else '❌'} episodes={len(rows_eps)} 准健康误报episodes={len(false_)} 延迟={d if d is not None else 'NA'} 行")
    g3 = sum(det) >= 2

    # ---------------- P7 CUSUM ----------------
    log("== P7 CUSUM 变点（unit 11 参考）==")
    z11 = scores[11]["z_norm"]
    mu0, sd0 = cal_blk.mean(), cal_blk.std()
    k, h = 0.5 * sd0, 4 * sd0
    g, cp = 0.0, None
    for i, z in enumerate(z11):
        g = max(0.0, g + z - mu0 - k)
        if g > h:
            cp = i
            break
    r11 = lab[11]
    cp_cyc = int(units_data[11]["cyc"][scores[11]["rows"][cp]]) if cp is not None else None
    log(f"  变点 cycle={cp_cyc} vs t_s=19（参考，不设门）")

    # ---------------- 门汇总 ----------------
    g4 = dt_ms <= 200
    gates = dict(G1_labels_official=bool(g5), G2_coverage=bool(g2), G3_events=bool(g3),
                 G4_latency=bool(g4), G1_auc=bool(g1), G1b_norm_vs_res=bool(g1b))
    verdict = "GO" if all([g5, g2, g3, g4, g1]) else ("GO-with-conditions" if (g5 and g3 and g4) else "NO-GO")
    log("")
    log(f"== 门汇总: {json.dumps(gates, ensure_ascii=False)} ==")
    log(f"== 决策: {verdict}（G1 败→按决策树改道；G1b 败→归一化降为消融）==")

    res = dict(gates=gates, verdict=verdict, ms_per_window=dt_ms, probe=probe,
               auc_full=auc_full, auc_late=auc_late, auc_res=auc_res,
               far_block=far_blk, far_full=far_full, Q_block=float(Q_blk), Q_full=float(Q_full),
               delays_rows=delays, far_episodes=fars, cusum_cp_cycle=cp_cyc)
    with open(os.path.join(OUT_DIR, "pilot_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(OUT_DIR, "pilot_report.md"), "w", encoding="utf-8") as f:
        f.write("# Pilot 验证报告（阶段 0.5）\n\n```\n" + "\n".join(REPORT) + "\n```\n")
    print("\n报告已写:", os.path.join(OUT_DIR, "pilot_report.md"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        with open(os.path.join(OUT_DIR, "pilot_report.md"), "w", encoding="utf-8") as f:
            f.write("# Pilot 验证报告（失败）\n\n```\n" + "\n".join(REPORT) + "\n```\n")
        raise
