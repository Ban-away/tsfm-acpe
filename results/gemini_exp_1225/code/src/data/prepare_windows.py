"""全 14 子集无泄漏窗口预处理与物理动态特征提取。

特性：
1. 严格不跨航班切窗（128s 上下文、60s 判断步长、首窗偏移 127）；
2. AGTF30 自动将第 4 路工况替换为 X_a[:, 10] = N1_target；
3. 强制 float64 累加计算标准化均值/标准差与三次多项式岭回归（规避 float32 归约误差）；
4. 预生成全部所需物理特征（严格无响应 y、无 X_v、无 T）：
   - U:        (N, 4, 128) float32 标准化工况序列
   - Y:        (N, 5) float32      原始 5 响应末端值 [Wf, T50, T30, Ps30, Nf]
   - D:        (N, 8, 64) float16  亚 patch 1Hz 相对末端轨迹（每 patch 16s×4 通道）
   - C_dyn:    (N, 56) float32     非对称瞬态驱动特征 [u_end(4), du_lags(28), du+(8), du-(8), range60(4), energy(4)]
   - F_xs:     (N, 14, 8) float32  可选：14 路物理传感器 8 点滞后差特征（用于 E0-c2 与 E3 气路图）
   - T_active: (N, 10) float32     仅作 E3 评估阶段部件级定位真值！严禁进入任何模型输入！
   - info:     (N, 6) float64      [part, unit, cycle, hs, elapsed, end_offset]
   - secs:     (N,) float64        退化累计运行秒数（仅评估时用于 by10/by20/hours）
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .build_labels import resolve_h5_path
from .schema import (
    AGTF30_REQ_XA_IDX,
    AGTF30_REQ_XA_NAME,
    COND_REORDER_IDX,
    CONTEXT_LENGTH,
    DECISION_STRIDE,
    FIRST_END_OFFSET,
    LAG_INDICES,
    RESP_NAMES,
    RESP_XS_IDX,
    XS_NAMES,
    assert_admissible_channels,
    detect_empirical_proxy_pairs,
    is_ncmapss,
)


def poly3_features(curr: np.ndarray) -> np.ndarray:
    """构造 4 维工况的三次完全多项式基矩阵（35 列含截距）。"""
    x = np.asarray(curr, dtype=np.float64)
    cols = [np.ones((len(x), 1), dtype=np.float64)]
    for deg in (1, 2, 3):
        for ids in itertools.combinations_with_replacement(range(x.shape[1]), deg):
            cols.append(x[:, ids].prod(axis=1, keepdims=True))
    return np.hstack(cols)


def fit_ridge_f64(z: np.ndarray, target: np.ndarray, alpha: float = 0.001) -> np.ndarray:
    """双精度闭式岭回归。"""
    m = np.asarray(z, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    gram = m.T @ m + alpha * np.eye(m.shape[1], dtype=np.float64)
    return np.linalg.solve(gram, m.T @ t)


def extract_cdyn_features(u_norm: np.ndarray) -> np.ndarray:
    """从标准化工况窗口 U(N, 4, 128) 提取 56 维非对称瞬态驱动特征。

    特征组成（全部严格只依赖工况 U，严禁含传感响应 y）：
      - u_end   (4):  窗口末端值
      - du_lags (28): 7 个滞后 (1,2,4,8,16,32,64s) 的 u(t_end-lag) - u_end
      - du_pos  (8):  一阶正向差分 du+ = max(du, 0) 在最近 60s 内的均值与最大值
      - du_neg  (8):  一阶负向差分 du- = max(-du, 0) 在最近 60s 内的均值与最大值
      - range60 (4):  最近 60s 极差（ptp）
      - energy  (4):  全 128s 相对末端均方根波动
    """
    end = u_norm[:, :, -1]                                 # (N, 4)
    du_lags = (u_norm[:, :, list(LAG_INDICES)] - end[:, :, None]).reshape(len(u_norm), -1)  # (N, 28)
    diff = np.diff(u_norm[:, :, -60:], axis=2)             # (N, 4, 59)
    du_pos = np.maximum(diff, 0.0)
    du_neg = np.maximum(-diff, 0.0)
    pos_feat = np.concatenate([du_pos.mean(axis=2), du_pos.max(axis=2)], axis=1)  # (N, 8)
    neg_feat = np.concatenate([du_neg.mean(axis=2), du_neg.max(axis=2)], axis=1)  # (N, 8)
    range60 = np.ptp(u_norm[:, :, -60:], axis=2)           # (N, 4)
    energy = np.sqrt(np.mean((u_norm - end[:, :, None]) ** 2, axis=2) + 1e-12)    # (N, 4)
    out = np.concatenate([end, du_lags, pos_feat, neg_feat, range60, energy], axis=1)
    return out.astype(np.float32)


def extract_subpatch_d(u_norm: np.ndarray) -> np.ndarray:
    """提取亚 patch 1Hz 相对末端轨迹 D: (N, 8, 64) float16。"""
    end = u_norm[:, :, -1:]
    rel = u_norm - end                                     # (N, 4, 128)
    d = rel.reshape(len(u_norm), 4, 8, 16).transpose(0, 2, 1, 3).reshape(len(u_norm), 8, 64)
    return d.astype(np.float16)


def compute_degradation_seconds(info: np.ndarray, labels_rows: List[list]) -> np.ndarray:
    """计算每个测试退化窗口的累计退化运行秒数（健康/非测试设为 -1e12）。"""
    t_start: Dict[Tuple[int, int], float] = {}
    cum_len: Dict[int, float] = {}
    for part, _sp, u, c, _b, n, hs, _ph, _el in labels_rows:
        if part == 2 and not hs:
            key = (int(u), int(c))
            t_start[key] = cum_len.get(int(u), 0.0)
            cum_len[int(u)] = t_start[key] + float(n)
    secs = np.array(
        [t_start.get((int(u), int(c)), -1e12) + float(end_off) + 1.0 for u, c, end_off in info[:, [1, 2, 5]]],
        dtype=np.float64,
    )
    return secs


def prepare_dataset(
    fam: str,
    data_root: Path,
    labels_json: Path,
    out_dir: Path,
    include_sensors: bool = True,
    include_leak_xv_demo: bool = False,
    overwrite: bool = False,
) -> Path:
    """为单个子集构建完整、无泄漏、双精度核验的数据包。"""
    import h5py

    fam_dir = out_dir / "prepared" / fam
    meta_file = fam_dir / "meta.npz"
    if meta_file.exists() and not overwrite:
        return fam_dir
    fam_dir.mkdir(parents=True, exist_ok=True)

    nc = is_ncmapss(fam)
    h5_path = resolve_h5_path(fam, data_root)
    rows = json.load(open(labels_json, "r", encoding="utf-8"))

    x_list, y_list, info_list = [], [], []
    f_xs_list, t_eval_list, xv_end_list = [], [], []

    with h5py.File(h5_path, "r") as h:
        xs_var = [v.decode() if isinstance(v, bytes) else str(v) for v in h["X_s_var"][:]]
        w_var = [v.decode() if isinstance(v, bytes) else str(v) for v in h["W_var"][:]]
        assert xs_var == list(XS_NAMES), f"{fam} X_s_var 不匹配: {xs_var}"
        assert [xs_var[i] for i in RESP_XS_IDX] == list(RESP_NAMES)
        assert w_var == ["alt", "Mach", "TRA", "T2"]
        if not nc:
            xa_name = h["X_a_var"][AGTF30_REQ_XA_IDX]
            xa_name = xa_name.decode() if isinstance(xa_name, bytes) else str(xa_name)
            assert xa_name == AGTF30_REQ_XA_NAME, f"{fam} X_a[10]={xa_name}"

        assert_admissible_channels(w_var + xs_var, allow_leak_demo=False)

        for sp in ("dev", "test"):
            w = h[f"W_{sp}"][:]
            xs = h[f"X_s_{sp}"][:]
            t_mod = h[f"T_{sp}"][:]
            a = h[f"A_{sp}"][:]
            req = h[f"X_a_{sp}"][:, AGTF30_REQ_XA_IDX] if not nc else None
            xv = h[f"X_v_{sp}"][:] if include_leak_xv_demo else None

            for part, split, u, c, b, n, hs, ph, elapsed in rows:
                if split != sp:
                    continue
                assert (a[b : b + n][:, [0, 1, 3]] == [u, c, hs]).all(), f"{fam} 标签对齐失败"
                seg_sha = hashlib.sha256(np.ascontiguousarray(w[b : b + n]).tobytes()).hexdigest()
                assert seg_sha == ph, f"{fam} W sha256 不匹配"

                ends = np.arange(b + FIRST_END_OFFSET, b + n, DECISION_STRIDE)
                if len(ends) == 0:
                    continue
                sl = ends[:, None] + np.arange(-FIRST_END_OFFSET, 1)
                assert sl.min() >= b and sl.max() <= b + n - 1

                xx = w[sl][:, :, list(COND_REORDER_IDX)].copy()
                if not nc:
                    xx[:, :, 3] = req[sl]
                x_list.append(xx.transpose(0, 2, 1).astype(np.float32))
                y_list.append(xs[ends][:, list(RESP_XS_IDX)].astype(np.float32))
                t_eval_list.append(t_mod[ends].astype(np.float32))
                info_list.extend([part, u, c, hs, elapsed, int(j - b)] for j in ends)

                if include_sensors:
                    s_win = xs[sl].transpose(0, 2, 1).astype(np.float32)  # (K, 14, 128)
                    f_xs_list.append(s_win)
                if include_leak_xv_demo and xv is not None:
                    xv_end_list.append(xv[ends].astype(np.float32))

            del w, xs, t_mod, a

    x_raw = np.vstack(x_list)
    y_raw = np.vstack(y_list)
    t_eval = np.vstack(t_eval_list)  # 仅评估用！
    info = np.asarray(info_list, dtype=np.float64)

    tr = np.flatnonzero(info[:, 0] == 0)
    va = np.flatnonzero(info[:, 0] == 1)
    te = np.flatnonzero(info[:, 0] == 2)
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert (info[np.r_[tr, va], 3] == 1).all(), f"{fam} 训/验含退化样本!"
    assert set(info[tr, 1]).isdisjoint(set(info[va, 1]) | set(info[te, 1]))
    assert set(info[va, 1]).isdisjoint(set(info[te, 1]))

    # 大幅调节阈值（使用原始量纲操纵量最近 60s 极差 P75）
    cut = float(np.quantile(np.ptp(x_raw[tr, 3, -60:], axis=1), 0.75))
    dyn = (np.ptp(x_raw[:, 3, -60:], axis=1) > cut).astype(bool)

    # 双精度统计量（仅健康训练窗）
    center = x_raw[tr, :, -1].mean(axis=0, dtype=np.float64)
    sd = x_raw[tr, :, -1].std(axis=0, dtype=np.float64, ddof=0) + 1e-8
    x_norm = ((x_raw.astype(np.float64) - center[None, :, None]) / sd[None, :, None]).astype(np.float32)

    y_f64 = y_raw.astype(np.float64)
    ym = y_f64[tr].mean(axis=0)
    sy = y_f64[tr].std(axis=0, ddof=0) + 1e-8
    y_norm = (y_f64 - ym) / sy

    # 三次完全多项式岭回归静态基准
    p_mat = poly3_features(x_norm[:, :, -1])
    beta = fit_ridge_f64(p_mat[tr], y_norm[tr], alpha=0.001)
    res = y_norm - p_mat @ beta  # sy 归一残差
    scale = res[tr].std(axis=0, ddof=0) + 1e-8
    res_scaled = (res / scale).astype(np.float32)

    # 亚 patch 与非对称驱动特征
    d_sub = extract_subpatch_d(x_norm)
    c_dyn = extract_cdyn_features(x_norm)
    secs = compute_degradation_seconds(info, rows)

    assert np.isfinite(x_norm).all() and np.isfinite(y_norm).all() and np.isfinite(res).all()
    assert np.isfinite(c_dyn).all()

    # 落盘（核心文件）
    np.save(fam_dir / "U.npy", x_norm)
    np.save(fam_dir / "Y_raw.npy", y_raw)
    np.save(fam_dir / "res_sy.npy", res.astype(np.float32))
    np.save(fam_dir / "res_scaled.npy", res_scaled)
    np.save(fam_dir / "D_subpatch.npy", d_sub)
    np.save(fam_dir / "C_dyn.npy", c_dyn)
    np.save(fam_dir / "T_eval_only.npy", t_eval)  # 仅评估定位用！

    # 可选：14 路物理传感器滞后差特征（8 点特征占内存小，仅需 N*14*8）
    proxy_pairs: List[Tuple[str, str]] = []
    if include_sensors and f_xs_list:
        s_all = np.vstack(f_xs_list)  # (N, 14, 128)
        assert np.isfinite(s_all).all(), f"{fam} X_s 含非有限值"
        s_tr = s_all[tr].astype(np.float64)
        sm = s_tr.mean(axis=(0, 2))
        ss = s_tr.std(axis=(0, 2), ddof=0) + 1e-6
        s_norm = ((s_all.astype(np.float64) - sm[None, :, None]) / ss[None, :, None]).astype(np.float32)
        s_end = s_norm[:, :, -1]
        s_lags = s_norm[:, :, list(LAG_INDICES)] - s_end[:, :, None]
        f_xs = np.concatenate([s_end[:, :, None], s_lags], axis=2).astype(np.float32)  # (N, 14, 8)
        # 仅用健康训练末端自动检测额外高共线代理对
        proxy_pairs = detect_empirical_proxy_pairs(s_all[tr, :, -1], XS_NAMES, r2_threshold=0.9995)
        np.save(fam_dir / "F_xs.npy", f_xs)
        np.savez(fam_dir / "sensor_stats.npz", sm=sm, ss=ss, proxy_pairs=np.array(proxy_pairs, dtype=object))

    # 仅作 E0 泄漏警示演示（严禁其余任何脚本读取！）
    if include_leak_xv_demo and xv_end_list:
        xv_end = np.vstack(xv_end_list)
        np.save(fam_dir / "LEAK_DEMO_ONLY_xv_end.npy", xv_end)

    # 论文 50/50 兼容早/晚段划分（按每台测试机组退化采样点数中点）
    half_early = np.zeros(len(info), dtype=bool)
    for u in np.unique(info[te, 1]):
        idx = np.flatnonzero((info[:, 0] == 2) & (info[:, 1] == u) & (info[:, 3] == 0))
        if len(idx) > 0:
            mid = len(idx) // 2
            half_early[idx[:mid]] = True

    np.savez(
        meta_file,
        fam=fam,
        info=info,
        dyn=dyn,
        cut=cut,
        secs=secs,
        half_early=half_early,
        center=center,
        sd=sd,
        ym=ym,
        sy=sy,
        beta=beta,
        scale=scale,
        tr_idx=tr,
        va_idx=va,
        te_idx=te,
        n_train=len(tr),
        n_val=len(va),
        n_test=len(te),
        proxy_pairs=np.array(proxy_pairs, dtype=object),
    )

    summary = {
        "fam": fam,
        "h5": str(h5_path),
        "n_total": int(len(info)),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "dyn_cut_p75": cut,
        "dyn_frac_test": float(dyn[te].mean()),
        "proxy_pairs_empirical": proxy_pairs,
        "train_units": sorted(int(u) for u in np.unique(info[tr, 1])),
        "val_units": sorted(int(u) for u in np.unique(info[va, 1])),
        "test_units": sorted(int(u) for u in np.unique(info[te, 1])),
        "include_sensors": bool(include_sensors),
    }
    json.dump(summary, open(fam_dir / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return fam_dir
