"""e0_c2_masked.py — E0 c2 本体（修复掩码版）：joint-both 式 raw768 TSFM 头 + W4+X_s14 掩码 144 维。

诚信修复背景：服务器 multichannel_1224/mc_train.py 的 c2 路径未应用逐目标掩码（仅 arm=='c'
有掩码），与 t11 预注册"掩码重构式"不符；存档 c2 残差含目标响应自身滞后输入（平凡复制）。
本脚本按预注册意图修复：预测目标 r 时屏蔽 r 自身 + 静态代理组（PROXY_GROUPS_STATIC）全部
8 点列，与 E0 的 c2_same_input_ridge / c2_same_input_mlp 严格同掩码同输入。

架构逐式对齐 joint_1224/joint.py Head(mode='both') + multichannel_1224/mc_train.py Head(xw)：
  Chronos-2 前 11 层 fp16 缓存（group attention fast 路径）+ 末层 [REG] 位 q+=Linear(4,768)(u_end)
  repeat_interleave(4) + RoPE + softmax + proj768->16 + head Linear(64+xw,64)->SiLU->Linear(64,5)
  + 恒定参照扣除（center=零窗编码, x0=[u_end,0]）。无亚 patch D（c2 原设计如此）。
协议（t11 预注册冻结）：8 epoch，AdamW lr .003 / wd .001，BS384，L1，clip1.0，
  1200 健康验证窗选轮（rng42），种子 42/123/789，残差 e=res_sy[ev]-pred*scale（sy 归一）。
发散判据：loss 非有限或 >1e6 -> FAILED.json + exit 3，不静默重跑。
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import load_prepared
from src.data.schema import FROZEN_DEV_SPLITS

_m02 = importlib.import_module("scripts.02_run_e0_repro_and_baselines")
_build_c2_feature_and_masks = _m02._build_c2_feature_and_masks

os.environ.setdefault("HF_HUB_OFFLINE", "1")
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = True

from chronos import Chronos2Pipeline
from chronos.chronos2.layers import AttentionOutput, Chronos2RotaryEmbedding as Rope


def fast(self, hidden_states, attention_mask, output_attentions=False):
    """group-attention 快速路径（逐式复制 joint_1224/prefix.py fast）。"""
    n, t, d = hidden_states.shape
    h = hidden_states.view(n // 4, 4, t, d).transpose(1, 2).reshape(-1, 4, d)
    h = h + self.self_attention(self.layer_norm(h), mask=None)[0]
    return AttentionOutput(hidden_states=h.reshape(n // 4, t, 4, d).transpose(1, 2).reshape(n, t, d), attn_weights=None)


class Head(nn.Module):
    """逐式复制 mc_train.Head(xw)（q+c both 架构），仅 forward 外部施加逐目标掩码。"""

    def __init__(self, xw):
        super().__init__()
        self.xw = xw
        self.proj = nn.Linear(768, 16)
        self.head = nn.Sequential(nn.Linear(64 + xw, 64), nn.SiLU(), nn.Linear(64, 5))
        self.add = nn.Linear(4, 768, bias=False)
        nn.init.zeros_(self.add.weight)

    def raw(self, h, x):
        b = len(x)
        a = last.layer[0]
        att = a.self_attention
        h = h.flatten(0, 1).float()
        n = len(h)
        z = a.layer_norm(h)

        def view(y):
            return y.reshape(n, -1, 12, 64).transpose(1, 2)

        q = att.q(z[:, 8:9])
        k = view(att.k(z))
        v = view(att.v(z))
        q = q + self.add(x[:, :4]).repeat_interleave(4, 0)[:, None]
        q = view(q)
        cos, sin = att.rope_embed(v, torch.arange(10, device=h.device)[None])
        _, k = Rope.apply_rotary_pos_emb(k, k, cos, sin)
        q, _ = Rope.apply_rotary_pos_emb(q, q, cos[:, 8:9], sin[:, 8:9])
        score = (q.float() @ k.float().transpose(-1, -2))
        u = (score.softmax(-1) @ v.float()).reshape(n, 1, 768)
        y = h[:, 8:9] + att.o(u)
        y = last.layer[1](y, attention_mask=None)[0]
        y = last.layer[2](y)
        y = norm(y)[:, 0].float()
        return self.head(torch.cat([self.proj(y).reshape(b, -1), x], 1))

    def forward(self, h, x):
        a = self.raw(h, x)
        x0 = torch.cat([x[:, :4], x[:, 4:] * 0], 1)
        a = a - self.raw(self.constant.expand(len(x), -1, -1, -1), x0)
        return a


last = None
norm = None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(models_root: Path):
    global last, norm
    M = Chronos2Pipeline.from_pretrained(str(models_root / "amazon" / "chronos-2"),
                                         device_map="cuda", local_files_only=True).model.eval().requires_grad_(False)
    for b in M.encoder.block:
        b.layer[1].forward = MethodType(fast, b.layer[1])
    last = M.encoder.block[-1]
    norm = M.encoder.final_layer_norm
    M.encoder.block = M.encoder.block[:-1]
    M.encoder.final_layer_norm = nn.Identity()
    return M


@torch.no_grad()
def ensure_cache(M, fam: str, U: np.ndarray, order: np.ndarray, cache_path: Path, batch_size: int = 256):
    """逐式复制 mc_train.ensure_cache：fp16 autocast，(N+1,4,10,768)，末行=零窗恒定参照。"""
    if cache_path.exists():
        print(f"{fam} cache exists {cache_path}", flush=True)
        return
    n = len(order)
    tmp = cache_path.with_suffix(".tmp")
    arr = np.memmap(str(tmp), dtype="float16", mode="w+", shape=(n + 1, 4, 10, 768))
    t0 = time.time()
    for i in range(0, n + 1, batch_size):
        z = U[order[i : i + batch_size]]
        if len(z) < batch_size:
            z = np.concatenate([z, np.zeros((1, 4, 128), "f")])
        zt = torch.tensor(z, device="cuda")
        gid = torch.arange(len(zt), device="cuda").repeat_interleave(4)
        with torch.autocast("cuda", dtype=torch.float16):
            h = M.encode(context=zt.flatten(0, 1), group_ids=gid, num_output_patches=1)[0].last_hidden_state.half()
        assert torch.isfinite(h).all(), f"{fam} cache non-finite at {i}"
        arr[i : i + len(z)] = h.reshape(len(z), 4, 10, -1).cpu().numpy()
        if (i // batch_size) % 100 == 0:
            print(f"{fam} cache {i}/{n} {round(time.time()-t0,1)}s", flush=True)
    arr.flush()
    del arr
    tmp.rename(cache_path)
    print(f"{fam} cache ready {round(time.time()-t0,1)}s", flush=True)


def job(fam, seed, bundle, xc2, masks, order, cache_path, out_dir: Path, epochs: int, device: str):
    global last, norm
    tag = f"{fam}.c2m_{seed}"
    tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
    n = len(tr)
    N = len(order)
    ev = np.r_[va, te]
    valid = np.random.default_rng(42).choice(len(va), min(1200, len(va)), replace=False) + n

    X = xc2[order]
    xw = X.shape[1]
    assert xw == 144
    # 修复掩码：逐目标屏蔽自身响应 + 静态代理组（与 Ridge/MLP 对照严格一致）
    Xc = []
    for r in range(5):
        Z = X.copy()
        Z[:, ~masks[r]] = 0.0
        Xc.append(torch.tensor(Z, device=device))
    Xt = torch.tensor(X, device=device)
    Y = torch.tensor(bundle.res_scaled[order], device=device)

    cpu = np.memmap(str(cache_path), mode="c", dtype="float16", shape=(N + 1, 4, 10, 768))
    H = torch.from_numpy(np.array(cpu[:n])).cuda()
    V = torch.from_numpy(np.array(cpu[valid])).cuda()
    center = torch.from_numpy(np.array(cpu[-1:])).cuda()

    torch.manual_seed(seed)
    model = Head(xw).cuda()
    model.constant = center

    # 稳态零点断言（both 架构恒定参照扣除）
    with torch.no_grad():
        z = Xt[:8].clone()
        z[:, 4:] = 0
        zc = []
        for r in range(5):
            zz = z.clone()
            zz[:, ~masks[r]] = 0.0
            zc.append(zz)
        outs = [model(center.expand(8, -1, -1, -1), zc[r])[:, r] for r in range(5)]
        zres = torch.stack(outs, 1).abs().max().item()
        assert zres < 1e-6, f"{tag} 稳态零点断言失败 {zres}"

    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    rng = np.random.default_rng(seed)
    best = 1e9
    epoch = 0
    state = copy.deepcopy(model.state_dict())
    valid_t = torch.tensor(valid, device=device)
    t0 = time.time()
    log_lines = [f"{tag} start n_train={n} n_val={len(va)} n_test={len(te)} xw={xw} zero_assert={zres:.2e}"]

    def predict(h, idx):
        outs = [model(h, Xc[r][idx])[:, r] for r in range(5)]
        return torch.stack(outs, 1)

    diverged = False
    for ep in range(epochs):
        model.train()
        for i in torch.tensor(rng.permutation(n), device=device).split(384):
            opt.zero_grad(set_to_none=True)
            loss = (predict(H[i], i) - Y[i]).abs().mean()
            if not torch.isfinite(loss) or float(loss.item()) > 1e6:
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if diverged:
            break
        model.eval()
        with torch.no_grad():
            val = float((torch.cat([predict(v, u) for v, u in zip(V.split(300), valid_t.split(300))]) - Y[valid]).abs().mean())
        if val < best:
            best = val
            epoch = ep + 1
            state = copy.deepcopy(model.state_dict())
        log_lines.append(f"ep{ep+1} val={val:.6f} best={best:.6f} sec={round(time.time()-t0,1)}")
        print(tag, log_lines[-1], flush=True)

    if diverged:
        json.dump({"tag": tag, "diverged": True, "ep": ep + 1}, open(out_dir / f"{tag}.FAILED.json", "w"), indent=2)
        raise RuntimeError(f"{tag} 训练发散（loss 非有限或 >1e6），FAILED.json 已留证")

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        preds = []
        for a in range(n, N, 512):
            b = min(a + 512, N)
            ii = torch.arange(a, b, device=device)
            hb = torch.from_numpy(np.array(cpu[a:b])).cuda()
            preds.append(predict(hb, ii))
        pred = torch.cat(preds).cpu().numpy()
    e = (bundle.res_sy[ev] - pred * bundle.scale[None, :]).astype("f")
    assert np.isfinite(e).all(), f"{tag} 残差非有限"

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{tag}.tmp.npy", e)
    (out_dir / f"{tag}.tmp.npy").rename(out_dir / f"{tag}.npy")
    torch.save({"weights": state, "epoch": epoch, "val": best, "arm": "c2_masked", "xw": xw}, out_dir / f"{tag}.pt")
    cfg = {
        "tag": tag, "family": fam, "seed": seed, "arm": "c2_masked",
        "architecture": "joint-both raw768 head (verbatim joint_1224/joint.py + mc_train.Head(xw=144)); masking FIXED per t11 preregistration",
        "masking": "per-target zeroing of self response + PROXY_GROUPS_STATIC 8-point columns (identical to c2_same_input_ridge/mlp)",
        "input": "W4(32)+X_s14(112)=144 lag-diff features from prepared C_dyn/F_xs",
        "epochs": epochs, "batch_size": 384, "lr": 0.003, "weight_decay": 0.001,
        "loss": "L1", "grad_clip": 1.0, "val_select": "1200 healthy val rng42",
        "best_epoch": epoch, "best_val": best, "diverged": False,
        "n_train": n, "n_val": len(va), "n_test": len(te),
        "train_units": sorted(int(u) for u in np.unique(bundle.info[tr, 1])),
        "val_units": sorted(int(u) for u in np.unique(bundle.info[va, 1])),
        "test_units": sorted(int(u) for u in np.unique(bundle.info[te, 1])),
        "head_params": sum(p.numel() for p in model.parameters()),
        "cache": str(cache_path), "cache_dtype": "float16", "cache_layers": "chronos2 first 11 layers + fast group attention",
        "residual_space": "sy-normalized: e = res_sy[ev] - pred*scale",
        "zero_assert_max": zres, "train_seconds": round(time.time() - t0, 1),
        "torch": torch.__version__, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "provenance_note": "archived multichannel c2 UNMASKED (mc_train.py bug) -> excluded; this is the corrected masked rerun",
    }
    json.dump(cfg, open(out_dir / f"{tag}.config.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    (out_dir / f"{tag}.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    hashes = {f"{tag}{suf}": sha256_file(out_dir / f"{tag}{suf}") for suf in [".npy", ".pt", ".config.json"]}
    json.dump(hashes, open(out_dir / f"{tag}.sha256.json", "w"), indent=2)
    print(tag, "DONE ep", epoch, "val", round(best, 5), "sec", round(time.time() - t0, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MVP4"])
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--cache-dir", type=Path, default=Path("/dev/shm"))
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    from scripts._common import resolve_families
    fams = resolve_families(args.datasets)
    out_dir = args.out_root / "e0_baselines" / "c2_masked"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    M = build_model(args.models_root)
    for fam in fams:
        bundle = load_prepared(args.out_root / "prepared" / fam, load_sensors=True)
        assert bundle.F_xs is not None, f"{fam} F_xs 缺失"
        if fam in FROZEN_DEV_SPLITS:
            sp = FROZEN_DEV_SPLITS[fam]
            assert sorted(int(u) for u in np.unique(bundle.info[bundle.tr_idx, 1])) == sorted(sp["train"])
            assert sorted(int(u) for u in np.unique(bundle.info[bundle.va_idx, 1])) == sorted(sp["val"])
            assert sorted(int(u) for u in np.unique(bundle.info[bundle.te_idx, 1])) == sorted(sp["test"])
        xc2, masks = _build_c2_feature_and_masks(bundle)
        order = np.r_[bundle.tr_idx, bundle.va_idx, bundle.te_idx]
        cache_path = args.cache_dir / f"e0c2m_{fam}"
        try:
            ensure_cache(M, fam, np.asarray(bundle.U), order, cache_path)
            for seed in args.seeds:
                tag = f"{fam}.c2m_{seed}"
                if (out_dir / f"{tag}.npy").exists():
                    print("skip", tag, flush=True)
                    continue
                try:
                    job(fam, seed, bundle, xc2, masks, order, cache_path, out_dir, args.epochs, "cuda")
                except Exception as e:
                    failed.append({"family": fam, "seed": seed, "error": f"{type(e).__name__}: {e}",
                                   "traceback": traceback.format_exc(limit=6)})
                    print(f"[FAILED] {tag}: {e}", flush=True)
                    if (out_dir / f"{tag}.FAILED.json").exists():
                        raise  # 发散立即停止，不静默重跑
                torch.cuda.empty_cache()
        finally:
            if cache_path.exists() and not args.keep_cache:
                cache_path.unlink()
                print(fam, "cache deleted", flush=True)
    import pandas as pd
    pd.DataFrame(failed, columns=["family", "seed", "error", "traceback"]).to_csv(out_dir / "failed_tasks_c2m.csv", index=False)
    print(f"C2M_DONE fams={fams} failed={len(failed)}", flush=True)
    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
