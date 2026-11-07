# -*- coding: utf-8 -*-
"""RCN 探针（服务器 GPU 版）。"""
import torch, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, "/root/autodl-tmp/code/src")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3
QUANTILES = [0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99]
TEST_UNITS = [11, 14, 15, 20]
REF_UNITS = [16, 18]

print("=== 加载 Chronos-2 ===")
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

norms = []
for name, mod in pipe.model.named_modules():
    if isinstance(mod, InstanceNorm):
        norms.append((name, mod))
        print(f"  InstanceNorm at: {name}")
assert norms, "未找到 InstanceNorm"
original_forwards = [norm.forward for _, norm in norms]

def set_rcn(ref_loc_np, ref_scale_np):
    ref_loc_1d = torch.tensor(ref_loc_np, device="cuda").float()  # (14,)
    ref_scale_1d = torch.tensor(ref_scale_np, device="cuda").float()
    for _, norm in norms:
        def make_rcn(rl, rs):
            def fwd(x, loc_scale=None):
                # x: (N, L) — 2D; 前 14 行=传感器，其余=元特征
                loc_self = torch.nanmean(x, dim=-1, keepdim=True)
                scale_self = torch.sqrt(((x - loc_self) ** 2).nanmean(dim=-1, keepdim=True) + 1e-8)
                loc = loc_self.clone()
                scale = scale_self.clone()
                nr = min(14, x.shape[0])
                loc[:nr] = rl[:nr].unsqueeze(-1)
                scale[:nr] = rs[:nr].unsqueeze(-1)
                scaled = (x - loc) / (scale + 1e-8)
                return scaled, (loc, scale)
            return fwd
        norm.forward = make_rcn(ref_loc_1d, ref_scale_1d)

def restore_norm():
    for (_, norm), orig in zip(norms, original_forwards):
        norm.forward = orig

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# 1. 健康参考嵌入
print("\n=== 1. 健康参考嵌入（RCN）===")
ref_embeds = []
for u in REF_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    mu_r = X[cyc < N_CYC].mean(axis=0)
    sd_r = X[cyc < N_CYC].std(axis=0) + 1e-8
    set_rcn(mu_r, sd_r)
    wt = window_ends(X.shape[0], W, 1, STRIDE)[:200]
    inputs = [{"target": X[t-W+1:t+1].T.astype(np.float32), "past_covariates": {}} for t in wt]
    embeds, _ = pipe.embed(inputs, batch_size=32)
    for emb in embeds:
        ref_embeds.append(emb[:, -2, :].mean(axis=0).numpy())
    print(f"  u{u}: {len(wt)} 窗")
restore_norm()
ref_embeds = np.array(ref_embeds)
ref_mean = ref_embeds.mean(axis=0)
ref_cov_inv = np.linalg.pinv(np.cov(ref_embeds, rowvar=False))

# 2. Test（RCN + z' + e）
print("\n=== 2. Test 机组（RCN: z' + e）===")
results = {}
for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    mu_r = X[cyc < N_CYC].mean(axis=0)
    sd_r = X[cyc < N_CYC].std(axis=0) + 1e-8
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    print(f"  u{u}: {len(wt)} 窗...", flush=True)
    set_rcn(mu_r, sd_r)
    z_list, e_list = [], []
    BS = 32
    for i in range(0, len(wt), BS):
        wb = wt[i:i+BS]
        inputs = [{"target": X[t-W+1:t+1].T.astype(np.float32), "past_covariates": {}} for t in wb]
        # z'
        q, _ = pipe.predict_quantiles(inputs, prediction_length=1,
                                       quantile_levels=QUANTILES, batch_size=BS)
        x_next = X[wb + 1]
        for j, qi in enumerate(q):
            qlo = qi[:, 0, 0].cpu().numpy()
            qhi = qi[:, 0, -1].cpu().numpy()
            s = np.maximum(np.maximum(qlo - x_next[j], 0), x_next[j] - qhi) / (qhi - qlo + 1e-8)
            z_list.append(np.sort(s)[-3:].mean())
        # e
        embeds, _ = pipe.embed(inputs, batch_size=BS)
        for emb in embeds:
            reg = emb[:, -2, :].mean(axis=0).numpy()
            diff = reg - ref_mean
            e_list.append(float(np.sqrt(max(diff @ ref_cov_inv @ diff, 0))))
        if (i // BS) % 20 == 0:
            print(f"    {i+BS}/{len(wt)}", flush=True)
    restore_norm()
    z_arr = np.array(z_list)
    e_arr = np.array(e_list)
    rows = wt + 1
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = rows >= t_s
    y_l = rows >= (t_s + 0.5 * (len(X) - t_s))
    zf = roc_auc_score(y, z_arr) if len(np.unique(y)) > 1 else float("nan")
    zl = roc_auc_score(y_l, z_arr) if len(np.unique(y_l)) > 1 else float("nan")
    ef = roc_auc_score(y, e_arr) if len(np.unique(y)) > 1 else float("nan")
    el = roc_auc_score(y_l, e_arr) if len(np.unique(y_l)) > 1 else float("nan")
    results[u] = {"z_full": zf, "z_late": zl, "e_full": ef, "e_late": el, "n": len(wt)}
    print(f"    z' 全={zf:.4f} 后={zl:.4f} | e 全={ef:.4f} 后={el:.4f}")

# 3. 汇总
print(f"\n{'='*60}")
print("RCN 探针结果（参考条件化归一化）")
print(f"{'='*60}")
print(f"{'机组':<8} {'z\'全':<10} {'z\'后':<10} {'e全':<10} {'e后':<10}")
print(f"{'(原自归一化)':<16} {'0.58':<10} {'0.47':<10} {'0.51':<10} {'0.51':<10}")
print("-"*50)
zl_list = []; el_list = []
for u, r in results.items():
    print(f"  u{u:<6} {r['z_full']:<10.4f} {r['z_late']:<10.4f} {r['e_full']:<10.4f} {r['e_late']:<10.4f}")
    if not np.isnan(r["z_late"]): zl_list.append(r["z_late"])
    if not np.isnan(r["e_late"]): el_list.append(r["e_late"])
zm = np.mean(zl_list) if zl_list else 0
em = np.mean(el_list) if el_list else 0
print(f"\n  z' 后期均值: {zm:.4f} (原 0.47)")
print(f"  e  后期均值: {em:.4f} (原 0.51)")
if zm > 0.6 or em > 0.6:
    print("  ✅ RCN 使模型恢复敏感 → 可继续 LoRA 训练优化")
elif zm > 0.55 or em > 0.55:
    print("  ⚠️ 弱信号 → 需续训愈合")
else:
    print("  ❌ RCN 零样本仍盲 → 需续训或接受 Branch B")

out = "/root/autodl-tmp/code/runs/rcn_probe_results.json"
with open(out, "w") as f:
    json.dump({"results": results, "z_mean_late": float(zm), "e_mean_late": float(em)}, f, indent=2)
print(f"\n结果已保存: {out}")
