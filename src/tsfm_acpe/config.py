# -*- coding: utf-8 -*-
"""配置系统：YAML + 默认值深合并 + DotDict 访问 + run_id/config 哈希。

铁律（正式实验执行计划 §四）：常数零硬编码——所有实验参数走本配置系统；
默认值 = pilot v4c 已验证取值（legacy/pilot/pilot_v3.py），改动须在 config yaml 中显式声明。
"""
import hashlib
import json
import os
import subprocess
from datetime import date

DEFAULTS = {
    "run": {
        "id": None,               # None → 自动生成 S{stage}-E{exp}-{date}-{git7}
        "exp": "E00",             # 实验编号（矩阵 E00–E9）
        "stage_no": 1,            # 排期阶段号（1–5）
        "seed": 0,
        "out_root": "runs",
        "ledger": "results/EXPERIMENTS.md",
        "append_ledger": False,
    },
    "data": {
        "kind": "ncmapss",        # ncmapss | cmapss | petrobras
        "path": None,             # h5 文件 / FD 目录 / csv 路径
        "dataset": "DS02",
        "units": None,            # None → calib+hold+test；显式列表则覆盖
        "splits": {"train": [2, 5, 10], "calib": [16, 18], "hold": [20], "test": [11, 14, 15]},
        "crc_manifest": None,     # crc_audit.json 路径（供账本数据 CRC 短码）
    },
    "window": {"W": 90, "H": 1, "stride": 30, "batch": 32},
    "q": {
        "early_w": 2000,          # 前 2000 窗 ≈ 6 周期（pilot EARLY_W）
        "k_bins": 6,              # 工况分箱数（pilot K_BINS）
        "min_per_bin": 10,
        "lo": 5.0, "hi": 95.0,    # 冻结包络分位
        "topk": 3,                # 通道聚合 top-k 均值（pilot）
        "detrend": "bin_mean",    # none | bin_mean（pilot v4c 已验证）| linear（docx §三(一)④，E03 对比）→ ADR-0005
        "seed": 0,                # KMeans random_state
    },
    "l": {
        "enabled": True,
        "model": "amazon/chronos-2",
        "device_map": "cuda",
        "quantiles": [0.05, 0.5, 0.95],
        "topk": 3,
        "cache": True,            # 分数缓存 npz（执行计划 §五：调参不重跑 GPU）
    },
    "calib": {
        "alpha": 0.05,
        "s_segment": "early_w",   # s 红线校准段：early_w（pilot 口径）| first_n_cycles（docx 修正口径）
        "s_segment_cycles": 3,    # first_n_cycles 的 N
        "z_segment": "quasi_healthy",  # z 红线校准段（docx：准健康段）
        "source": "self",         # self=机内校准 | cross=calib 机组合并（E00b 交换性检验）
    },
    "cusum": {
        "k_mode": "percentile",   # percentile（正分位，ADR-0002）| sigma（0.5σ₀ 旧法，仅回归用）
        "k_percentile": 90.0,     # 拟取 90 分位，待标定（docx §四(三)④）
        "h_sigma": 5.0,
        "h2_sigma": 8.0,          # 故障级第二宣告阈 h₂（docx §三(三)，待标定）
    },
    "fusion": {"M": 10, "N": 3, "min_episode": 2},   # M 窗 N 次踩线确认；episode 最短窗数（pilot=2）
    "m1": {
        "enabled": False,        # True → M1 接管 z'(→zl 槽)/ν(→scores_det 槽)/h_err
        "metaref": True,         # ν 协变量模式（ADR-0012 默认非侵入）
        "lora": False,           # LoRA delta（M1b/M1 启用）
        "lora_rank": 8,
        "type_cov": False,       # V/T/P/S/C 类型协变量（G3 迁移用）
        "aux": False,            # 健康延续辅助头（条件启用，ADR-0011）
        "aux_ckpt": None,
        "quantiles": [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
    },
    "eval": {
        "roll_win": 100,          # 滚动均值 AUC 主口径（ADR-0001）
        "late_frac": 0.5,         # “后期”= t_s 与 eol 中点之后（pilot）
        "far_protocol": "post_warmup_qh",  # post_warmup_qh（pilot 旧口径）| first_n_cycles | cross_unit_first_n
        "far_baseline_cycles": 3, # FAR 健康基线 = 前 3 周期（ADR-0001）
        "onset_cycle": 1,         # 退化 onset 约定：cycle 1（0-based，pilot 发现）
    },
    "gates": {
        "auc_roll_late_min": 0.7,
        "auc_cycle_min": 0.75,
        "far_max": None,          # None → = calib.alpha
        "latency_ms_max": 200.0,
        "onset_min_detected": 3,  # test 机组检出数下限
    },
}


class DotDict(dict):
    """dict with attribute access (read-only semantics by convention)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError:
            raise AttributeError(k)
        return DotDict(v) if isinstance(v, dict) else v

    def __setattr__(self, k, v):
        self[k] = v


def _deep_merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None, overrides=None):
    """YAML → 深合并默认值 → DotDict。overrides: 点路径字典 {"calib.alpha": 0.01}"""
    import yaml
    user = {}
    if path:
        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
    cfg = DotDict(_deep_merge(DEFAULTS, user))
    cfg["_meta"] = {"config_path": os.path.abspath(path) if path else None}
    for dot, val in (overrides or {}).items():
        parts = dot.split(".")
        d = cfg
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    if cfg["gates"]["far_max"] is None:
        cfg["gates"]["far_max"] = cfg["calib"]["alpha"]
    return cfg


def git_commit(short=7):
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip()[:short] if out.returncode == 0 else "nogit"
    except Exception:
        return "nogit"


def make_run_id(cfg):
    if cfg["run"]["id"]:
        return cfg["run"]["id"]
    return "S{sn}-{exp}-{d}-{g}".format(
        sn=cfg["run"]["stage_no"], exp=cfg["run"]["exp"], d=date.today().strftime("%Y%m%d"), g=git_commit())


def config_hash(cfg, section="q"):
    """配置子树 → 短哈希（缓存键，防'缓存与配置不符'的静默错误）"""
    blob = json.dumps(cfg[section], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:8]


def dump_resolved(cfg, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1, default=str)
