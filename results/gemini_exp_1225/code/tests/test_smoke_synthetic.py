"""纯 CPU 合成数据冒烟测试（无需 .h5 和大模型权重即可验证全部核心模块与数学不变量！）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.prepare_windows import extract_cdyn_features, extract_subpatch_d
from src.data.schema import (
    ALL14_FAMILIES,
    assert_admissible_channels,
    build_gaspath_dag_mask,
    detect_empirical_proxy_pairs,
    get_node_names,
)
from src.eval.audit_controls import run_age_negative_controls
from src.eval.metrics import evaluate_component_localization, evaluate_residuals_by_unit, robust_score
from src.eval.trend_detectors import evaluate_trend_suite
from src.losses.physics_losses import PhysicsCompositeLoss, thermo_consistency_loss
from src.models.attention_physics import PhysicsCrossAttentionHead
from src.models.baselines import CNNAEBaseline, DilatedTCNBaseline, E8OrigUnifiedHead, FullZeroAdapterBaseline, LagMLPBaseline
from src.models.distillation import DistillationLoss, LightweightStudentSSM
from src.models.gaspath_graph import GasPathCausalGraphModel, extract_cond_8feat
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.icl_retriever import apply_unit_icl_correction
from src.models.lpv_ssm import LPVSSMFastStream
from src.utils.stats_tests import compare_paired, holm_bonferroni


def test_schema_and_dag() -> None:
    assert len(ALL14_FAMILIES) == 14
    try:
        assert_admissible_channels(["alt", "SmHPC"])
        raise AssertionError("应拦截 SmHPC 泄漏通道!")
    except ValueError:
        pass

    allow, dist = build_gaspath_dag_mask("DS02", mode="strict_dag")
    names = get_node_names("DS02")
    assert allow.shape == (18, 18) and dist.shape == (18, 18)
    # 严禁下游 -> 上游
    assert (dist[allow] >= 0).all(), "strict_dag 出现下游->上游反向边!"
    # 严禁代理对相互可见
    for a, b in [("Ps30", "P40"), ("P15", "P21"), ("T30", "Nc")]:
        ia, ib = names.index(a), names.index(b)
        assert not allow[ia, ib] and not allow[ib, ia], f"代理对 {a}-{b} 未屏蔽!"
    print("[PASS] Schema & 气路站位 DAG 掩码不变量通过")


def test_scheme_a_physics_attention() -> None:
    torch.manual_seed(0)
    u = torch.randn(8, 4, 128).numpy()
    d = torch.from_numpy(extract_subpatch_d(u).astype(np.float32))
    c_dyn = torch.from_numpy(extract_cdyn_features(u))
    h_tok = torch.randn(8, 4, 8, 32)
    net = PhysicsCrossAttentionHead(in_tsfm_dim=32, d_model=64, n_heads=4, cdyn_dim=56, use_zero_gate=True)
    pred, aux = net(d, c_dyn, h_tok)
    assert pred.shape == (8, 5) and torch.isfinite(pred).all()
    pred.abs().mean().backward()

    # 稳态精确归零断言
    net.eval()
    with torch.no_grad():
        z_pred, _ = net(torch.zeros(4, 8, 64), torch.zeros(4, 56), torch.randn(4, 4, 8, 32))
        assert z_pred.abs().max().item() < 1e-6, f"稳态未归零: {z_pred.abs().max().item()}"
    print("[PASS] 方案 A 物理核化交叉注意力 + 稳态精确归零通过")


def test_scheme_b_lpv_ssm_and_flagship() -> None:
    torch.manual_seed(0)
    ssm = LPVSSMFastStream(n_states=32)
    u = torch.randn(6, 4, 128)
    p, s_last, aux = ssm(u)
    assert p.shape == (6, 5) and s_last.shape == (6, 32) and torch.isfinite(p).all()
    assert ((aux["lam_mean"] > 0) & (aux["lam_mean"] < 1)).all()
    # 常数序列输入 -> 稳态精确归零
    u_const = torch.ones(4, 4, 128) * 2.5
    p0, s0, _ = ssm(u_const)
    assert p0.abs().max().item() < 1e-6 and s0.abs().max().item() < 1e-6

    # 完整融合模型 B+A+D + 条件隔离梯度断言!
    d = torch.from_numpy(extract_subpatch_d(u.numpy()).astype(np.float32))
    c_dyn = torch.from_numpy(extract_cdyn_features(u.numpy()))
    y_target = torch.randn(6, 5, requires_grad=True)
    flagship = SlowFastPhysicsTSFM(tsfm_global_dim=32, tsfm_token_dim=32, fusion_mode="hypernet", use_phys_attn=True, use_hetero=True)
    pred, scale_b, f_aux = flagship(u, d, c_dyn, torch.randn(6, 4, 8, 32), torch.randn(6, 32))
    assert pred.shape == (6, 5) and scale_b is not None and scale_b.shape == (6, 5)
    # 断言 scale_b 完全不依赖目标 y_target
    grad_y = torch.autograd.grad(scale_b.sum(), y_target, allow_unused=True)[0]
    assert grad_y is None, "异方差头绝不能依赖目标响应 y!"
    loss = PhysicsCompositeLoss(use_hetero=True, hsic_age_w=0.1, hsic_static_dyn_w=0.05)(
        y_target.detach(), pred, scale_b, f_aux["s_last"], c_dyn[:, :4], torch.rand(6)
    )
    loss.backward()
    assert torch.isfinite(loss)
    print("[PASS] 方案 B LPV-SSM + 旗舰 B+A+D + 条件异方差梯度隔离通过")


def test_scheme_c_graph() -> None:
    torch.manual_seed(0)
    model = GasPathCausalGraphModel(fam="DS02", mode="strict_dag", d_model=32, n_heads=4, n_layers=2)
    u = torch.randn(5, 4, 128)
    f_c = extract_cond_8feat(u)
    f_xs = torch.randn(5, 14, 8)
    pred, _ = model(f_c, f_xs)
    assert pred.shape == (5, 14) and torch.isfinite(pred).all()
    loss = thermo_consistency_loss(pred, f_xs[:, :, 0])
    loss.backward()
    print("[PASS] 方案 C 气路站位有向因果图注意力通过")


def test_baselines_and_distillation() -> None:
    u = torch.randn(4, 4, 128)
    c = torch.randn(4, 56)
    d = torch.randn(4, 8, 64)
    z = torch.randn(4, 4, 8, 32)
    assert LagMLPBaseline(56)(c).shape == (4, 5)
    assert DilatedTCNBaseline(cdyn_dim=56)(u, c).shape == (4, 5)
    assert CNNAEBaseline(5, 128)(torch.randn(4, 5, 128)).shape == (4, 5, 128)
    assert FullZeroAdapterBaseline(32, use_subpatch_d=True)(z, c[:, :32], d).shape == (4, 5)
    recon, mu, lv = E8OrigUnifiedHead(in_dim=4 * 16, n_channels=5, seq_len=128)(torch.randn(4, 64), c[:, :4])
    assert recon.shape == (4, 5, 128) and mu.shape == (4, 64) and lv.shape == (4, 64)
    st = LightweightStudentSSM(n_states=16, cdyn_dim=56, teacher_state_dim=32)
    ps, bs, s_last = st(u, c)
    kd = DistillationLoss()(torch.randn(4, 5), ps, bs, st.state_adapter(s_last), torch.randn(4, 5), torch.ones(4, 5), torch.randn(4, 32))
    kd.backward()
    assert torch.isfinite(kd)
    print("[PASS] 全基线 & 方案 E 三元蒸馏通过")


def test_eval_trend_icl_stats() -> None:
    rng = np.random.default_rng(7)
    rows = []
    # 1 台验证机（全健康 200 点）+ 2 台测试机（前 100 健康、后 100 缓慢退化）
    for part, u in [(1, 1), (2, 2), (2, 3)]:
        for i in range(200):
            cyc = i // 10 + 1
            off = 127 + (i % 10) * 60
            hs = 1 if (part == 1 or i < 100) else 0
            el = -1.0 if hs == 1 else (i - 100) / 100.0
            rows.append([part, u, cyc, hs, el, off])
    info = np.array(rows, dtype=np.float64)
    n = len(info)
    dyn = rng.random(n) > 0.75
    secs = np.where(info[:, 3] == 0, (np.arange(n) % 200 - 100) * 60.0 + 1.0, -1e12)
    half_early = (info[:, 3] == 0) & (info[:, 4] < 0.5)
    # 模拟缓慢正漂移
    drift = np.where(info[:, 3] == 0, info[:, 4] * 1.5, 0.0)[:, None]
    res = rng.normal(0, 0.2, size=(n, 5)) + drift
    va_m = info[:, 0] == 1
    te_m = info[:, 0] == 2
    c_dyn = rng.normal(size=(n, 56)).astype(np.float32)

    df_u = evaluate_residuals_by_unit("DS02", "toy", 42, res, info, dyn, secs, half_early)
    assert len(df_u) == 2 and np.isfinite(df_u["auc_full"]).all()
    scores = robust_score(res, va_m)
    df_tr = evaluate_trend_suite("DS02", "toy", 42, scores, res, info, dyn, secs, half_early, cma_windows=(0, 20), ewma_lambdas=(0.1,), cusum_kappas=(1.0,), fp100_budgets=(1.0,))
    assert len(df_tr) > 0
    age = run_age_negative_controls("DS02", "toy", scores, info, secs)
    assert "time_only_early_auc" in age
    res_icl, meta_icl = apply_unit_icl_correction(res, info, c_dyn, va_m, te_m, healthy_flights_per_unit=3, top_k=4)
    assert meta_icl["n_units_aligned"] == 3 and np.isfinite(res_icl).all()

    t_eval = np.zeros((n, 10), dtype=np.float32)
    t_eval[info[:, 3] == 0, 4] = -0.02  # HPC 退化
    loc = evaluate_component_localization(["fan", "LPC", "HPC", "HPT", "LPT"], np.tile([0.1, 0.2, 0.9, 0.1, 0.1], (n, 1)), t_eval, info)
    assert loc["top1"] == 1.0

    stat = compare_paired([0.008, 0.007, 0.009, 0.006], [0.010, 0.009, 0.011, 0.008], higher_is_better=False)
    assert stat["w"] == 4 and len(holm_bonferroni([0.01, 0.04, 0.2])) == 3
    print("[PASS] 双口径评估 / 因果趋势检测器 / 机龄负对照 / 方案 F ICL / 部件定位 / Holm 检验全部通过")


if __name__ == "__main__":
    test_schema_and_dag()
    test_scheme_a_physics_attention()
    test_scheme_b_lpv_ssm_and_flagship()
    test_scheme_c_graph()
    test_baselines_and_distillation()
    test_eval_trend_icl_stats()
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY.")
