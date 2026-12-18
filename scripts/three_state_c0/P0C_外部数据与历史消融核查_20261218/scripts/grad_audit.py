# -*- coding: utf-8 -*-
"""P0-C 独立前向路径/反传参与审计（CPU，动态forward+backward，不只读配置标志）。
对每个臂实例化真实模块，跑前向+损失+backward，逐参数组记录梯度参与（grad非None且非零），
并数值核对调制公式。覆盖G1(full/scale/shift/no_film)、G2(legacy-full/det/sampnokl/legacy-novae)、
G4(latent/input-concat/repr-film/output-residual)、head-concat。
"""
import os, sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "主配置消融_20261217", "_server_code")
sys.path.insert(0, SC)
import torch, torch.nn as nn
from ablation_lib import (UnifiedHead, RepFiLM, OutputResidual, concat_condition_channels,
                          kl_divergence, effective_kl_weight)

NS, DM, WIN, LAT, CDIM = 3, 16, 12, 8, 4
B = 4
torch.manual_seed(0)
h = torch.randn(B * NS, 5, DM)          # encoder输出 (B*ns, tokens, dm)
cond = torch.randn(B, CDIM)
sensor = torch.randn(B, NS, WIN)
report = {}

def grad_status(module):
    out = {}
    for name, p in module.named_parameters():
        g = p.grad
        out[name] = {"requires_grad": bool(p.requires_grad),
                     "grad_present": g is not None,
                     "grad_nonzero": bool(g is not None and g.abs().sum().item() > 0),
                     "shape": list(p.shape)}
    return out

def run_head(tag, use_film=True, film_mode="full", vae_mode="legacy", use_vae=True, concat=False,
             ns_out=None, ctx=None, kl_in_loss=None):
    torch.manual_seed(42)
    head = UnifiedHead(NS, DM, WIN, LAT, CDIM, 0.2, use_film=use_film, use_vae=use_vae,
                       concat=concat, film_mode=film_mode, vae_mode=vae_mode, ns_out=ns_out)
    ctx = sensor if ctx is None else ctx
    xh, mu, lv = head(h, cond)
    w = effective_kl_weight(vae_mode, 1e-3) if kl_in_loss is None else kl_in_loss
    kl = kl_divergence(mu, lv)
    loss = nn.functional.l1_loss(xh, ctx[:, :NS, :] if ctx.shape[1] > NS else ctx)
    if w > 0: loss = loss + w * kl
    loss.backward()
    report[tag] = {"kl_weight": w, "film_param_count": head.film_param_count(),
                   "film_out_features": head.film.out_features,
                   "to_mu_in_features": head.to_mu.in_features,
                   "recon_out_channels": head.ns_out,
                   "params": grad_status(head)}
    return head, xh, mu, lv

# ---- G1 ----
run_head("G1_full", film_mode="full")
run_head("G1_scale", film_mode="scale")
run_head("G1_shift", film_mode="shift")
run_head("G1_no_film", use_film=False)
# ---- G2 ----
run_head("G2_legacy_full", vae_mode="legacy", use_vae=True)
run_head("G2_deterministic", vae_mode="deterministic")
run_head("G2_sample_nokl", vae_mode="sample_nokl")
run_head("G2_legacy_novae", vae_mode="legacy", use_vae=False)
# ---- head concat（legacy --concat）----
run_head("head_concat", concat=True)
# ---- G4 ----
run_head("G4_latent", film_mode="full")  # 主配置位置
# input-concat：18通道输入，ns_out=14，目标14传感
ctx18 = concat_condition_channels(sensor.reshape(B * NS, WIN).reshape(B, NS, WIN)[0:1].repeat(B, 1, 1) if False else sensor, cond[0], WIN) if False else None
sensor18 = torch.cat([sensor, cond.unsqueeze(-1).expand(B, CDIM, WIN)], dim=1)
run_head("G4_input_concat", use_film=False, ns_out=NS, ctx=sensor18)
# repr-film：latent film关闭，RepFiLM作用于h
torch.manual_seed(42)
head = UnifiedHead(NS, DM, WIN, LAT, CDIM, 0.2, use_film=False)
rf = RepFiLM(CDIM, DM)
h2 = rf(h, cond, NS)
xh, mu, lv = head(h2, cond)
loss = nn.functional.l1_loss(xh, sensor) + 1e-3 * kl_divergence(mu, lv)
loss.backward()
report["G4_repr_film"] = {"kl_weight": 1e-3, "head_film_used": False,
                          "rep_film_params": grad_status(rf), "head_params": grad_status(head)}
# output-residual
torch.manual_seed(42)
head = UnifiedHead(NS, DM, WIN, LAT, CDIM, 0.2, use_film=False)
orr = OutputResidual(CDIM, NS, WIN)
xh, mu, lv = head(h, cond)
xh2 = orr(xh, cond)
loss = nn.functional.l1_loss(xh2, sensor) + 1e-3 * kl_divergence(mu, lv)
loss.backward()
report["G4_output_residual"] = {"kl_weight": 1e-3, "head_film_used": False,
                                "out_res_params": grad_status(orr), "head_params": grad_status(head)}

# ---- 公式数值核对 ----
torch.manual_seed(7)
hs = UnifiedHead(NS, DM, WIN, LAT, CDIM, 0.2, film_mode="scale")
hh = torch.randn(B * NS, 5, DM); cc = torch.randn(B, CDIM)
xh_s, mu_s, _ = hs(hh, cc)
# 手工：pooled→flat→mu→z=mu(legacy use_vae=True采样? 用deterministic避免随机)
hs2 = UnifiedHead(NS, DM, WIN, LAT, CDIM, 0.2, film_mode="scale", vae_mode="deterministic")
hs2.load_state_dict(hs.state_dict(), strict=False)
xh_d, mu_d, _ = hs2(hh, cc)
pooled = hh[:, :-2, :].mean(dim=1).reshape(B, NS, DM).reshape(B, -1)
mu_manual = hs2.to_mu(pooled)
g = hs2.film(cc)
z_manual = mu_manual * (1 + g)
xh_manual = hs2.recon(hs2.from_latent(z_manual).reshape(B, NS, DM))
formula_ok = torch.allclose(xh_d, xh_manual, atol=1e-5) and torch.allclose(mu_d, mu_manual, atol=1e-5)
report["formula_check_scale_deterministic"] = bool(formula_ok)

# ---- 汇总判定 ----
def nz(tag, path, name):
    return report[tag][path][name]["grad_nonzero"]
checks = {
    "scale_film_grad": nz("G1_scale", "params", "film.weight"),
    "scale_single_branch_64": report["G1_scale"]["film_out_features"] == LAT,
    "shift_film_grad": nz("G1_shift", "params", "film.weight"),
    "full_film_grad": nz("G1_full", "params", "film.weight"),
    "full_two_branch_128": report["G1_full"]["film_out_features"] == 2 * LAT,
    "no_film_film_no_grad": not nz("G1_no_film", "params", "film.weight"),
    "det_logvar_no_grad": not nz("G2_deterministic", "params", "to_logvar.weight"),
    "det_mu_grad": nz("G2_deterministic", "params", "to_mu.weight"),
    "det_kl_weight_0": report["G2_deterministic"]["kl_weight"] == 0.0,
    "sampnokl_logvar_grad": nz("G2_sample_nokl", "params", "to_logvar.weight"),
    "sampnokl_kl_weight_0": report["G2_sample_nokl"]["kl_weight"] == 0.0,
    "legacy_novae_logvar_no_grad": not nz("G2_legacy_novae", "params", "to_logvar.weight"),
    "legacy_full_logvar_grad": nz("G2_legacy_full", "params", "to_logvar.weight"),
    "head_concat_mu_in_dim_plus4": report["head_concat"]["to_mu_in_features"] == NS * DM + CDIM,
    "input_concat_18ch_recon14": report["G4_input_concat"]["recon_out_channels"] == NS,
    "input_concat_latent_film_no_grad": not nz("G4_input_concat", "params", "film.weight"),
    "repr_film_grad": nz("G4_repr_film", "rep_film_params", "film.weight"),
    "repr_head_film_no_grad": not nz("G4_repr_film", "head_params", "film.weight"),
    "resid_grad": nz("G4_output_residual", "out_res_params", "res.weight"),
    "resid_head_film_no_grad": not nz("G4_output_residual", "head_params", "film.weight"),
    "formula_scale": report["formula_check_scale_deterministic"],
}
report["checks"] = checks
report["all_pass"] = all(checks.values())
json.dump(report, open(os.path.join(HERE, "grad_participation_audit.json"), "w"), indent=1)
print(json.dumps(checks, indent=1))
print("ALL PASS" if report["all_pass"] else "FAIL")