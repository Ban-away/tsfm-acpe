"""精确通道常量、禁输入检查与气路物理站位 DAG 构建。

所有索引均已对照 dyn_1360226/prep.py、multichannel_1224/prep_sensors.py、
e8_1224/indep_prep.py 与 gaspath_audit_features/DS02.channel_features.csv 核实。
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np

# 14 个完整子集
NCMAPSS_FAMILIES: Tuple[str, ...] = (
    "DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"
)
AGTF30_FAMILIES: Tuple[str, ...] = ("HPC", "HPT", "HPTLPT", "LPCHPC", "ALL")
MVP4_FAMILIES: Tuple[str, ...] = ("DS02", "DS04", "HPC", "HPTLPT")
ALL14_FAMILIES: Tuple[str, ...] = NCMAPSS_FAMILIES + AGTF30_FAMILIES

# HDF5 原始字段顺序
W_VAR_RAW: Tuple[str, ...] = ("alt", "Mach", "TRA", "T2")
COND_REORDER_IDX: Tuple[int, ...] = (0, 1, 3, 2)  # -> [alt, Mach, T2, TRA]
COND_NAMES_NC: Tuple[str, ...] = ("alt", "Mach", "T2", "TRA")
COND_NAMES_AG: Tuple[str, ...] = ("alt", "Mach", "T2", "N1_target")
AGTF30_REQ_XA_IDX: int = 10
AGTF30_REQ_XA_NAME: str = "N1_target"

# 14 路物理传感器（严格按 HDF5 X_s_var 顺序）
XS_NAMES: Tuple[str, ...] = (
    "T24", "T30", "T48", "T50",
    "P15", "P2", "P21", "P24", "Ps30", "P40", "P50",
    "Nf", "Nc", "Wf",
)
# 5 个目标健康响应
RESP_XS_IDX: Tuple[int, ...] = (13, 3, 1, 8, 11)
RESP_NAMES: Tuple[str, ...] = ("Wf", "T50", "T30", "Ps30", "Nf")

# 禁输入（X_v 在 AGTF30 上含 SmFan/SmLPC/SmHPC 导致 AUC=1.0 泄漏；T 为退化真值）
FORBIDDEN_XV_SUBSTRINGS: Tuple[str, ...] = ("SmFan", "SmLPC", "SmHPC", "phi", "T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32", "W48", "W50")
AGTF30_NA_XV: Tuple[str, ...] = ("W31", "W32")

# 窗口与滞后差常数
CONTEXT_LENGTH: int = 128
DECISION_STRIDE: int = 60
FIRST_END_OFFSET: int = 127
LAG_INDICES: Tuple[int, ...] = (126, 125, 123, 119, 111, 95, 63)  # 1/2/4/8/16/32/64s

# 气路物理站位顺序（用于方案 C 热力站位因果图注意力 DAG）
STATION_MAP: Dict[str, int] = {
    "alt": 0, "Mach": 0, "T2": 0, "TRA": 0, "N1_target": 0,
    "P2": 1, "P21": 1, "P15": 1, "Nf": 1,
    "T24": 2, "P24": 2,
    "T30": 3, "Ps30": 3, "Nc": 3,
    "Wf": 4, "P40": 4,
    "T48": 5,
    "T50": 6, "P50": 6,
}

# 静态高共线代理组（r >= 0.999；预测任意成员时屏蔽同组全部成员防平凡复制）
PROXY_GROUPS_STATIC: Tuple[Tuple[str, ...], ...] = (
    ("Ps30", "P40"),
    ("P15", "P21"),
    ("T30", "Nc"),
)

# 部件-传感站位映射（仅用于 E3 评估阶段部件级定位 Top-1 / Top-3）
COMPONENT_SENSORS: Dict[str, Tuple[str, ...]] = {
    "fan": ("P2", "P21", "P15", "Nf"),
    "LPC": ("T24", "P24"),
    "HPC": ("T30", "Ps30", "Nc"),
    "HPT": ("T48",),
    "LPT": ("T50", "P50"),
}

# 开发 4 集冻结划分（与 joint_1224/frozen_protocol.json 完全一致）
FROZEN_DEV_SPLITS: Dict[str, Dict[str, List[int]]] = {
    "DS02": {"train": [2, 5, 10, 16], "val": [18], "test": [11, 14, 15, 20]},
    "DS04": {"train": [1, 2, 3, 4, 5], "val": [6], "test": [7, 8, 9, 10]},
    "HPC": {
        "train": [12, 15, 17, 18, 19, 21, 23, 25, 26, 27, 28, 29, 31, 32, 33, 34,
                  36, 37, 38, 39, 42, 43, 44, 46, 47, 49, 50, 51, 52, 54, 56, 58, 59],
        "val": [2, 3, 4, 5, 6, 7, 8, 9, 13],
        "test": [1, 10, 11, 14, 16, 20, 22, 24, 30, 35, 40, 41, 45, 48, 53, 55, 57, 60],
    },
    "HPTLPT": {
        "train": [17, 19, 20, 22, 24, 26, 27, 28, 31, 32, 33, 35, 36, 37, 38, 39,
                  40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 57, 58],
        "val": [5, 6, 7, 8, 13, 14, 15, 16, 18],
        "test": [1, 2, 3, 4, 9, 10, 11, 12, 21, 23, 25, 29, 30, 34, 55, 56, 59, 60],
    },
}


def is_ncmapss(fam: str) -> bool:
    return fam.startswith("DS")


def get_node_names(fam: str) -> List[str]:
    """返回 18 个合规图节点名称：[W4] + [X_s14]。"""
    cond = list(COND_NAMES_NC if is_ncmapss(fam) else COND_NAMES_AG)
    return cond + list(XS_NAMES)


def assert_admissible_channels(names: Sequence[str], allow_leak_demo: bool = False) -> None:
    """硬断言：禁止任何 X_v / T / 标签通道进入检测输入。"""
    if allow_leak_demo:
        return
    for n in names:
        if n in FORBIDDEN_XV_SUBSTRINGS or n.endswith("_mod") or n in ("hs", "elapsed", "RUL", "HI"):
            raise ValueError(f"检测到禁输入泄漏通道: {n!r}（仅允许 W4 + X_s14）")


def build_gaspath_dag_mask(
    fam: str = "DS02",
    mode: str = "strict_dag",
    extra_proxy_pairs: Sequence[Tuple[str, str]] = (),
    rng_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """构建 18×18 气路物理站位图注意力掩码与热力距离矩阵。

    Args:
        fam: 子集名称（仅影响第 4 个工况通道命名）。
        mode:
            - "strict_dag": 仅允许 station(src) <= station(dst) 且非自身/非代理；
            - "full_no_proxy": 允许除自身与代理外全部节点互看（全连接对照）；
            - "full_with_proxy": 仅屏蔽自身（反面对照：验证平凡复制风险）；
            - "random_matched": 与 strict_dag 同边密度但随机置换的负对照。
        extra_proxy_pairs: 训练集自动检出的额外高共线代理对。
        rng_seed: random_matched 种子。

    Returns:
        allow_mask: bool (18, 18)，True 表示允许 dst(行) 关注 src(列)。
        dist_mat:   float32 (18, 18)，站位热力距离 station(dst) - station(src)。
    """
    nodes = get_node_names(fam)
    n = len(nodes)
    stations = np.array([STATION_MAP[name] for name in nodes], dtype=np.int32)
    dist_mat = (stations[:, None] - stations[None, :]).astype(np.float32)

    # 代理屏蔽矩阵
    proxy_block = np.eye(n, dtype=bool)
    name_to_idx = {name: i for i, name in enumerate(nodes)}
    all_groups = [tuple(g) for g in PROXY_GROUPS_STATIC] + [tuple(p) for p in extra_proxy_pairs]
    for grp in all_groups:
        idxs = [name_to_idx[g] for g in grp if g in name_to_idx]
        for a in idxs:
            for b in idxs:
                proxy_block[a, b] = True

    strict = (stations[None, :] <= stations[:, None]) & (~proxy_block)
    # 保证每个工况源节点至少保留自身（防止 softmax 全 -inf）
    for i in range(4):
        if not strict[i].any():
            strict[i, i] = True

    if mode == "strict_dag":
        return strict, dist_mat
    if mode == "full_no_proxy":
        allow = ~proxy_block
    elif mode == "full_with_proxy":
        allow = ~np.eye(n, dtype=bool)
    elif mode == "random_matched":
        allow = np.zeros((n, n), dtype=bool)
        rng = np.random.default_rng(rng_seed)
        # 仅在传感器行（4..17）按每行相同入度随机采样（且不采样自身和代理）
        for r in range(4):
            allow[r, :] = strict[r, :]
        for r in range(4, n):
            k = int(strict[r].sum())
            cand = np.flatnonzero(~proxy_block[r])
            pick = rng.choice(cand, size=min(k, len(cand)), replace=False)
            allow[r, pick] = True
    else:
        raise ValueError(f"未知图掩码模式: {mode}")

    for i in range(n):
        if not allow[i].any():
            allow[i, i] = True
    return allow, dist_mat


def detect_empirical_proxy_pairs(
    x_train_end: np.ndarray,
    names: Sequence[str],
    r2_threshold: float = 0.9995,
) -> List[Tuple[str, str]]:
    """在健康训练末端值上自动检测高共线代理对（仅用健康训练数据，防泄漏）。"""
    arr = np.asarray(x_train_end, dtype=np.float64)
    std = arr.std(axis=0)
    valid = std > 1e-12
    pairs: List[Tuple[str, str]] = []
    if valid.sum() < 2:
        return pairs
    corr = np.zeros((arr.shape[1], arr.shape[1]), dtype=np.float64)
    corr[np.ix_(valid, valid)] = np.corrcoef(arr[:, valid].T)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if corr[i, j] ** 2 >= r2_threshold:
                pairs.append((names[i], names[j]))
    return pairs
