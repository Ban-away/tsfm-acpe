"""8 款异构时序大模型统一骨干适配器（惰性导入 + 缺失自动标记，绝不阻断其余实验）。

统一接口：
    encode(x: Tensor(B, 4, 128)) -> (h_tokens: Tensor(B, P, D), h_global: Tensor(B, D))
并支持 chronos2 的 disable_instance_norm（IdentityNorm）跨模型验证开关。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

BACKBONE_REL_PATHS: Dict[str, str] = {
    "chronos2": "amazon/chronos-2",
    "random_chronos2": "amazon/chronos-2",
    "flowstate": "ibm/flowstate-r1",
    "random_flowstate": "ibm/flowstate-r1",
    "tirex2": "NX-AI/TiRex",
    "random_tirex2": "NX-AI/TiRex",
    "moirai2": "Salesforce/moirai-2.0-R-small",
    "moirai": "Salesforce/moirai-1.1-R-base",
    "sundial": "thuml/sundial-base-128m",
    "timesfm25": "google/timesfm-2.5-200m-pytorch",
    "granite_ttm": "ibm/granite-ttm",
    "moment": "AutonLab/MOMENT-1-base",
}

# E5b 干净对照（captain 2026-12-25 批准）：random_* 变体与预训练版同架构同配置，
# 仅权重随机初始化（固定 init 种子 456，仿 random_chronos2 约定；训练种子 42/123/789
# 由 07 脚本传入），唯一变量 = 预训练 vs 随机。pca_dim 与预训练版一致
# （random_flowstate=8 / random_tirex2=32，见 07 的 PCA_DIM_BY_BACKBONE）。
RANDOM_INIT_SEED = 456
RANDOM_VARIANTS = ("random_chronos2", "random_flowstate", "random_tirex2")


class IdentityNorm(nn.Module):
    """论文核心改造：替换逐窗 InstanceNorm，保留渐变退化所需的跨窗口水平差异。"""

    def forward(self, x: torch.Tensor, *args, **kwargs):
        if len(args) > 0:
            return x, (torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype),
                       torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype))
        return x


def _check_pkg(pkg_name: str) -> bool:
    try:
        __import__(pkg_name)
        return True
    except Exception:
        return False


def probe_backbone_status(models_root: Path) -> Dict[str, Dict[str, object]]:
    """检查各 TSFM 权重与 Python 依赖是否就绪。"""
    pkg_map = {
        "chronos2": "chronos",
        "random_chronos2": "chronos",
        "flowstate": "tsfm_public",
        "random_flowstate": "tsfm_public",
        "tirex2": "tirex",
        "random_tirex2": "tirex",
        "moirai2": "uni2ts",
        "moirai": "uni2ts",
        "sundial": "transformers",
        "timesfm25": "timesfm",
        "granite_ttm": "tsfm_public",
        "moment": "momentfm",
    }
    report: Dict[str, Dict[str, object]] = {}
    for name, rel in BACKBONE_REL_PATHS.items():
        p = models_root / rel
        has_weights = p.exists() and any(p.glob("*.safetensors")) or (p.exists() and any(p.glob("*.bin")))
        has_pkg = _check_pkg(pkg_map[name])
        if name in RANDOM_VARIANTS:
            status = "READY" if (p.exists() and has_pkg) else ("MISSING_PKG" if not has_pkg else "MISSING_WEIGHTS")
        elif has_weights and has_pkg:
            status = "READY"
        elif not has_pkg:
            status = "MISSING_PKG"
        else:
            status = "MISSING_WEIGHTS"
        report[name] = {"status": status, "path": str(p), "pkg": pkg_map[name], "has_pkg": has_pkg, "has_weights": bool(has_weights)}
    return report


class UnifiedTSFMAdapter(nn.Module):
    """统一骨干封装：输出 (h_tokens: (B, P, D), h_global: (B, D)) 或 4 通道张量 (B, 4, P, D)。"""

    def __init__(
        self,
        name: str,
        models_root: Path,
        device: str = "cuda",
        disable_instance_norm: bool = False,
        out_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.device_str = device
        self.disable_instance_norm = disable_instance_norm
        self.out_dim = out_dim
        self._encode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self.native_dim: int = 0
        self._load(name, models_root, device)

    def _load(self, name: str, models_root: Path, device: str) -> None:
        if name == "none":
            self.native_dim = 1
            return

        model_dir = models_root / BACKBONE_REL_PATHS[name]
        if name in ("chronos2", "random_chronos2"):
            from chronos import Chronos2Pipeline
            m = Chronos2Pipeline.from_pretrained(str(model_dir), device_map="cpu", local_files_only=True).model
            if name == "random_chronos2":
                torch.manual_seed(456)
                m = type(m)(m.config)
            if self.disable_instance_norm and hasattr(m, "instance_norm"):
                m.instance_norm = IdentityNorm()
            self.backbone = m.to(device).eval().requires_grad_(False)
            self.native_dim = int(m.config.d_model)

            def _enc(x: torch.Tensor) -> torch.Tensor:
                gid = torch.arange(len(x), device=x.device).repeat_interleave(x.size(1))
                h = self.backbone.encode(context=x.flatten(0, 1), group_ids=gid, num_output_patches=1)[0].last_hidden_state
                return h[:, :9].reshape(len(x), x.size(1), 9, -1)  # (B, 4, 9, D)

            self._encode_fn = _enc

        elif name == "moment":
            from momentfm.models.moment import MOMENT
            import json
            from safetensors.torch import load_file
            cfg = json.load(open(model_dir / "config.json"))
            m = MOMENT(cfg, model_kwargs={"enable_gradient_checkpointing": False})
            w = load_file(str(model_dir / "model.safetensors"))
            m.load_state_dict(w, strict=False)
            self.backbone = m.to(device).eval().requires_grad_(False)
            # MOMENT-1-base 的 config.d_model 为 None（骨干为 flan-t5-base），
            # 依次回退 t5_config.d_model / 768，避免 int(None) 崩溃。
            nd = cfg.get("d_model") or (cfg.get("t5_config") or {}).get("d_model") or 768
            self.native_dim = int(nd)

            def _enc(x: torch.Tensor) -> torch.Tensor:
                return self.backbone.embed(x_enc=x, reduction="none").embeddings  # (B, 4, P, D)

            self._encode_fn = _enc

        elif name == "moirai":
            import json
            from safetensors.torch import load_file
            from hydra.utils import instantiate
            from uni2ts.model.moirai.module import MoiraiModule
            cfg = json.load(open(model_dir / "config.json"))
            if "distr_output" in cfg and isinstance(cfg["distr_output"], dict):
                cfg["distr_output"] = instantiate(cfg["distr_output"], _convert_="all")
            m = MoiraiModule(**cfg)
            w = load_file(str(model_dir / "model.safetensors"))
            m.load_state_dict(w, strict=False)
            self.backbone = m.to(device).eval().requires_grad_(False)
            self.native_dim = int(cfg.get("d_model", 768))

            def _enc(x: torch.Tensor) -> torch.Tensor:
                b, c, t_len = x.shape
                if self.disable_instance_norm:
                    z = x.reshape(b, c * (t_len // 16), 16)
                else:
                    loc = x.mean(-1, keepdim=True)
                    std = x.std(-1, keepdim=True).clamp_min(1e-5)
                    z = ((x - loc) / std).reshape(b, c * (t_len // 16), 16)
                p = t_len // 16
                t = torch.arange(c * p, device=x.device).expand(b, -1)
                h = self.backbone.in_proj(nn.functional.pad(z, (0, 112)), torch.full_like(t, 16))
                return self.backbone.encoder(
                    h, torch.ones(b, c * p, c * p, dtype=torch.bool, device=x.device), time_id=t % p, var_id=t // p
                ).reshape(b, c, p, -1)

            self._encode_fn = _enc

        elif name == "moirai2":
            # Moirai-2.0 架构与 1.x 不同：Moirai2Module（d_ff/patch_size/num_predict_token/quantile_levels），
            # in_proj 接收 [scaled_target, observed_mask] 拼接，注意力用 packed_causal_attention_mask。
            import json
            from safetensors.torch import load_file
            from uni2ts.model.moirai2.module import Moirai2Module, packed_causal_attention_mask
            cfg = json.load(open(model_dir / "config.json"))
            if "quantile_levels" in cfg:
                cfg["quantile_levels"] = tuple(cfg["quantile_levels"])
            m = Moirai2Module(**cfg)
            w = load_file(str(model_dir / "model.safetensors"))
            m.load_state_dict(w, strict=False)
            self.backbone = m.to(device).eval().requires_grad_(False)
            self.native_dim = int(cfg["d_model"])
            ps = int(m.patch_size)

            def _enc(x: torch.Tensor) -> torch.Tensor:
                b, c, t_len = x.shape
                p = t_len // ps
                z = x.reshape(b, c * p, ps)
                mask = torch.ones_like(z)
                t = torch.arange(c * p, device=x.device).expand(b, -1)
                sid = torch.arange(b, device=x.device)[:, None].expand(b, c * p)
                tid, vid = t % p, t // p
                if self.disable_instance_norm:
                    scaled = z
                else:
                    loc, scale = self.backbone.scaler(z, mask, sid, vid)
                    scaled = (z - loc) / scale
                reprs = self.backbone.in_proj(torch.cat([scaled, mask], dim=-1))
                reprs = self.backbone.encoder(
                    reprs, packed_causal_attention_mask(sid, tid), time_id=tid, var_id=vid
                )
                return reprs.reshape(b, c, p, -1)

            self._encode_fn = _enc

        elif name == "timesfm25":
            from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module, util, revin
            m = TimesFM_2p5_200M_torch_module()
            m.load_checkpoint(str(model_dir / "model.safetensors"))
            self.backbone = m.to(device).eval().requires_grad_(False)
            self.native_dim = 1280

            def _enc(x: torch.Tensor) -> torch.Tensor:
                b, c, _ = x.shape
                a = x.reshape(-1, 4, 32)
                mask = torch.zeros_like(a, dtype=torch.bool)
                n = mu = sig = a.new_zeros(len(a))
                means, scales = [], []
                for i in range(4):
                    (n, mu, sig), _ = util.update_running_stats(n, mu, sig, a[:, i], mask[:, i])
                    means.append(mu); scales.append(sig)
                z = a if self.disable_instance_norm else revin(a, torch.stack(means, 1), torch.stack(scales, 1), reverse=False)
                return self.backbone(z, mask)[0][1].reshape(b, c, 4, -1)

            self._encode_fn = _enc

        elif name in ("flowstate", "random_flowstate"):
            # FlowState-r1 无 auto_map remote code，须用 tsfm_public 专用类；
            # 取 S5 编码器逐时间步隐状态（min_context=1 保留全部 T 步，而非仅末步预测态）。
            # r1 权重 config.json 缺 out_gating/patch/stride（0.3.12 代码需要）：
            # ckpt 无 output_gate 权重 → out_gating=False；patch/stride 仅在 L=None 时用，置 1 无害。
            import json
            from tsfm_public import FlowStateModel
            from tsfm_public.models.flowstate.configuration_flowstate import FlowStateConfig
            cfg = FlowStateConfig(**json.load(open(model_dir / "config.json")))
            cfg.out_gating = False
            cfg.patch = 1
            cfg.stride = 1
            if name == "random_flowstate":
                # E5b 同架构随机对照：不加载预训练权重，固定种子随机初始化（仿 random_chronos2）
                torch.manual_seed(RANDOM_INIT_SEED)
                m = FlowStateModel(cfg)
            else:
                m = FlowStateModel.from_pretrained(str(model_dir), config=cfg, local_files_only=True)
            self.backbone = m.to(device).eval().requires_grad_(False)
            self.native_dim = int(m.config.encoder_state_dim)

            def _enc(x: torch.Tensor) -> torch.Tensor:
                b, c, t_len = x.shape
                tf = x.flatten(0, 1).transpose(0, 1).unsqueeze(-1)  # (T, B*4, 1) 时间优先单变量
                if self.backbone.config.with_missing:
                    tf = torch.cat([tf, torch.zeros_like(tf)], dim=-1)
                if not self.disable_instance_norm:
                    tf, _, _ = self.backbone.norm(tf.transpose(0, 1), "norm")
                    tf = tf.transpose(0, 1)
                emb = self.backbone.embed(tf)
                enc = self.backbone.encoder(emb, scale_factor=1.0, min_context=1)
                h = enc.last_hidden_state if hasattr(enc, "last_hidden_state") else enc[0]
                return h.transpose(0, 1).reshape(b, c, t_len, -1)  # (B, 4, T, D)

            self._encode_fn = _enc

        elif name == "granite_ttm":
            # TTM-r2 须用 TinyTimeMixerForPrediction；context_length=512 > 窗长128，
            # 左侧零填充 + past_observed_mask=0 标记填充段（官方短上下文做法）。
            # 编码器 tokens 取 backbone_hidden_state (B*C, 1, num_patches, d_model)，
            # 而非 hidden_states[-1]（那是 decoder 展平表征）。
            from tsfm_public import TinyTimeMixerForPrediction
            from tsfm_public.models.tinytimemixer.configuration_tinytimemixer import TinyTimeMixerConfig
            cfg = TinyTimeMixerConfig.from_pretrained(str(model_dir))
            if self.disable_instance_norm:
                cfg.scaling = None  # NOPScaler，保留跨窗水平差异
            m = TinyTimeMixerForPrediction.from_pretrained(str(model_dir), config=cfg, local_files_only=True)
            self.backbone = m.to(device).eval().requires_grad_(False)
            self.native_dim = int(m.config.d_model)
            ctx = int(m.config.context_length)

            def _enc(x: torch.Tensor) -> torch.Tensor:
                b, c, t_len = x.shape
                xt = x.flatten(0, 1)  # (B*4, T) 通道独立
                if t_len < ctx:
                    pad = xt.new_zeros(len(xt), ctx - t_len)
                    past = torch.cat([pad, xt], dim=1)
                    mask = torch.cat([torch.zeros_like(pad), torch.ones_like(xt)], dim=1)
                else:
                    past = xt[:, -ctx:]
                    mask = torch.ones_like(past)
                out = self.backbone(
                    past_values=past.unsqueeze(-1),
                    past_observed_mask=mask.unsqueeze(-1),
                    output_hidden_states=True,
                    return_dict=True,
                )
                h = out.backbone_hidden_state.squeeze(1)  # (B*4, num_patches, D)
                return h.reshape(b, c, h.size(1), -1)

            self._encode_fn = _enc

        elif name in ("tirex2", "random_tirex2"):
            # TiRex 无标准 config.json，用官方 TiRexZero.from_pretrained 读本地 model.ckpt；
            # 官方 _embed_context 返回去填充后的逐层隐状态 (B, P, L, D)，取最后一层。
            # 注意：tirex 1.4.2 本地路径须指向 ckpt 文件本身（传目录会 IsADirectoryError）。
            from tirex import TiRexZero
            if name == "random_tirex2":
                # E5b 同架构随机对照：仅取 ckpt 的 hyper_parameters（架构配置），
                # 不加载 state_dict；固定种子随机初始化（仿 random_chronos2）。
                ck = torch.load(str(model_dir / "model.ckpt"), map_location="cpu", weights_only=True)
                hp = ck["hyper_parameters"]
                del ck
                torch.manual_seed(RANDOM_INIT_SEED)
                m = TiRexZero(backend="torch", **hp)
                # tirex 库的 sLSTM 门控/循环核/偏置均为 nn.Parameter(torch.empty)（仅靠
                # checkpoint 填充，库内无任何 init）；随机变体必须显式初始化，否则残留
                # 未初始化内存→bf16 递归溢出 NaN。采用标准稳定方案（如实记录）：
                # 门控与循环核 normal(0, 1/sqrt(fan_in_per_head))，偏置置零；
                # MultiHeadLayerNorm.weight 库内已 zeros（残差 1+w）、RMSNorm ones、
                # FFN/ResidualBlock 为 nn.Linear 默认 kaiming，均无需干预。
                for blk in m.blocks:
                    sl = blk.slstm_layer
                    for gate in (sl.fgate, sl.igate, sl.zgate, sl.ogate):
                        nn.init.normal_(gate.weight, 0.0, float(gate.weight.shape[-1]) ** -0.5)
                    cell = sl.slstm_cell
                    nn.init.normal_(cell._recurrent_kernel_, 0.0, float(cell._recurrent_kernel_.shape[1]) ** -0.5)
                    nn.init.zeros_(cell._bias_)
                m = m.to(device)
            else:
                m = TiRexZero.from_pretrained(str(model_dir / "model.ckpt"), backend="torch", device=device)
            self.backbone = m.eval().requires_grad_(False)
            self.native_dim = int(m.config.block_kwargs["embedding_dim"])
            if self.disable_instance_norm:
                #  tokenizer 内置 StandardScaler 实例归一化；换 NOP 保留跨窗水平差异
                class _NOPScaler:
                    def scale(self, data):
                        return data, None
                self.backbone.tokenizer.scaler = _NOPScaler()

            def _enc(x: torch.Tensor) -> torch.Tensor:
                b, c, t_len = x.shape
                ctx = x.flatten(0, 1)  # (B*4, T) 单变量
                hs = self.backbone._embed_context(ctx)  # (B*4, P, num_layers, D)
                h = hs[:, :, -1, :]
                return h.reshape(b, c, h.size(1), -1)

            self._encode_fn = _enc

        elif name == "sundial":
            # Sundial 为生成式，auto_map 仅映射 AutoModelForCausalLM；
            # 取基座 SundialModel 的 encoder 隐状态（input_token_len=16 → P=T/16）。
            # transformers 5.x 兼容：use_cache=False 绕过已移除的 DynamicCache.from_legacy_cache；
            # attention_mask=None（remote code 的 mask 长度为 patch 级，传原始长度会尺寸失配）。
            from transformers import AutoModelForCausalLM
            m = AutoModelForCausalLM.from_pretrained(
                str(model_dir), trust_remote_code=True, local_files_only=True
            )
            self.backbone = m.to(device).eval().requires_grad_(False)
            self.native_dim = int(m.config.hidden_size)
            # transformers 5.x meta-device 初始化不会物化 non-persistent buffer：
            # SundialRotaryEmbedding 的 cos_cached/sin_cached/inv_freq 可能残留未初始化内存
            # （偶发 NaN，随进程分配器状态变化）。加载后按解析式确定性重建全部 rotary 缓存。
            base_m = self.backbone.model if hasattr(self.backbone, "model") else self.backbone.transformer
            for layer in base_m.layers:
                re = layer.self_attn.rotary_emb
                re.inv_freq = 1.0 / (re.base ** (
                    torch.arange(0, re.dim, 2, dtype=torch.int64).float().to(device) / re.dim))
                re._set_cos_sin_cache(seq_len=re.max_position_embeddings, device=device, dtype=torch.float32)

            def _enc(x: torch.Tensor) -> torch.Tensor:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                b, c, t_len = x.shape
                xt = x.flatten(0, 1)  # (B*4, T)
                base = self.backbone.model if hasattr(self.backbone, "model") else self.backbone.transformer
                # remote code 直接用 F.scaled_dot_product_attention + finfo.min 加性掩码，
                # sm75(2080Ti) 上 mem-efficient 后端会偶发 NaN → 强制 MATH 后端保证数值稳定。
                with sdpa_kernel([SDPBackend.MATH]):
                    out = base(input_ids=xt, attention_mask=None, use_cache=False, return_dict=True)
                h = out.last_hidden_state  # (B*4, P, D)
                return h.reshape(b, c, h.size(1), -1)

            self._encode_fn = _enc
        else:
            raise ValueError(f"未知骨干名称: {name}")

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (h_tokens_4d: (B, 4, P, D), h_global: (B, D))。"""
        if self.name == "none" or self._encode_fn is None:
            b = x.size(0)
            z = x.new_zeros(b, 4, 8, 1)
            return z, x.new_zeros(b, 1)
        h4 = self._encode_fn(x).float()
        h_global = h4.mean(dim=(1, 2))
        return h4, h_global


def fit_pca_and_cache(
    adapter: UnifiedTSFMAdapter,
    u_all: np.ndarray,
    tr_idx: np.ndarray,
    out_path: Path,
    pca_dim: int = 32,
    batch_size: int = 256,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """用健康训练窗拟合 PCA 并全量缓存 (tokens: (N,4,P,pca_dim) fp16, global: (N,pca_dim) fp16)。"""
    import numpy as np

    tok_file = out_path.with_suffix(".tokens.npy")
    glb_file = out_path.with_suffix(".global.npy")
    if tok_file.exists() and glb_file.exists():
        return np.load(tok_file, mmap_mode="r"), np.load(glb_file, mmap_mode="r")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 用最多 4000 个健康训练窗拟合 PCA 投影（严格无测试泄漏）
    rng = np.random.default_rng(42)
    fit_idx = rng.choice(tr_idx, size=min(4000, len(tr_idx)), replace=False)
    samples = []
    for i in range(0, len(fit_idx), batch_size):
        xb = torch.tensor(u_all[fit_idx[i : i + batch_size]], device=device, dtype=torch.float32)
        h4, _ = adapter.encode(xb)
        samples.append(h4.cpu())
    z_fit = torch.cat(samples, dim=0)  # (Nf, 4, P, D)
    p_len = z_fit.size(2)
    flat = z_fit.flatten(0, 2)
    mean = flat.mean(dim=0)
    flat_c = flat - mean
    d_in = flat_c.size(1)
    k = min(pca_dim, d_in)
    _, eigvecs = torch.linalg.eigh((flat_c.T @ flat_c) / max(len(flat_c), 1))
    v = eigvecs[:, -k:]
    sc = (flat_c @ v).std(dim=0).clamp_min(1e-5)

    mean_g, v_g, sc_g = mean.to(device), v.to(device), sc.to(device)
    n_total = len(u_all)
    tok_mm = np.lib.format.open_memmap(tok_file, mode="w+", dtype=np.float16, shape=(n_total, 4, p_len, k))
    glb_mm = np.lib.format.open_memmap(glb_file, mode="w+", dtype=np.float16, shape=(n_total, k))

    for i in range(0, n_total, batch_size):
        j = min(i + batch_size, n_total)
        xb = torch.tensor(u_all[i:j], device=device, dtype=torch.float32)
        h4, _ = adapter.encode(xb)
        proj = (((h4 - mean_g) @ v_g) / sc_g).clamp(-30.0, 30.0)
        tok_mm[i:j] = proj.half().cpu().numpy()
        glb_mm[i:j] = proj.mean(dim=(1, 2)).half().cpu().numpy()
    tok_mm.flush()
    glb_mm.flush()
    del tok_mm, glb_mm
    return np.load(tok_file, mmap_mode="r"), np.load(glb_file, mmap_mode="r")
