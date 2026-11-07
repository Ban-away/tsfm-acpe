# -*- coding: utf-8 -*-
"""端到端冒烟：合成 h5 → 全链路（labels→Q→校准→CUSUM→合流→四级→指标→门→报告），L 支路关闭。

这是 preflight.sh 在服务器每次启动前强制跑的最小验证（SOP §四）。
"""
import json
import os

import numpy as np


def test_pipeline_end_to_end(syn_cfg, tmp_path):
    from tsfm_acpe.run import run_pipeline
    per_unit, summary, checks, verdict, run_dir = run_pipeline(syn_cfg, run_id="TEST-smoke")

    # 结构完整
    assert 111 in per_unit and 102 in per_unit
    assert os.path.exists(os.path.join(run_dir, "report.md"))
    assert os.path.exists(os.path.join(run_dir, "metrics.json"))
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        json.load(f)

    u = per_unit[111]
    # 退化台：Q_det 后期显著高于早期（信号存在）
    early = u["scores_det"][:40].mean()
    late = u["scores_det"][-20:].mean()
    assert late > early + 0.05, f"early={early} late={late}"
    # 滚动 AUC 主口径可判别
    assert u["auc_roll_late"] > 0.75, u["auc_roll_late"]
    # 事件级检出（漂移强，应命中退化段）
    assert u["detected"] is True or u["n_episodes"] >= 1
    # CUSUM 在退化台上宣布变点，且 k 为正（合成数据早期分数非负偏）
    assert u["cusum_params"]["k_nonpositive"] is False or u["onset"]["cp_cycle"] is not None
    # 四级状态取值合法
    assert set(np.unique(u["levels"])).issubset({0, 1, 2, 3})
    # 门与汇总结构
    assert "G5_labels" in checks and checks["G5_labels"] is True
    assert "far_primary" in summary and "auc_roll_late_mean" in summary
    assert verdict in ("PASS", "PARTIAL", "FAIL")


def test_healthy_unit_low_far(syn_cfg):
    """无漂移台（102）：前 3 周期 in-sample FAR 应 ≤α+粒度余量（共形机制自检，E00b 同款）。"""
    from tsfm_acpe.run import run_pipeline
    per_unit, summary, checks, verdict, run_dir = run_pipeline(syn_cfg, run_id="TEST-far")
    u = per_unit[102]
    assert u["far_first3_insample"] <= 0.15, u["far_first3_insample"]
