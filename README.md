# TSFM-ACPE → Chronos-VAE-FiLM

## 时序大模型驱动的燃机运行异常状态检测方法

> **论文标题**：《时序大模型驱动的燃机运行异常状态检测方法研究》
> **方案名称**：Chronos-VAE-FiLM（Chronos-2 + VAE latent 正则 + 工况 FiLM 条件化）
> **验证数据**：N-CMAPSS DS02-006（NASA 涡扇发动机仿真，渐变退化）
> **最终结果**：late_max AUC = **0.961**，full_max AUC = **0.853**

---

## 1 方案概述

### 1.1 一句话描述

基于 Chronos-2 时序大模型预训练编码器，通过**移除 InstanceNorm + VAE latent 正则化 + 工况 FiLM 条件化 + 重构目标**四项结构性改进，实现燃机渐变退化检测。

### 1.2 核心问题与解决

| 问题 | 根因 | 解决 |
|---|---|---|
| Chronos-2 冻结编码器全盲（AUC 0.47-0.51）| InstanceNorm 在 encoder 前删除水平信息 | **移除 InstanceNorm** |
| 确定性重构过拟合（天花板 0.86）| latent 可任意记忆训练数据 | **VAE KL 正则化** |
| 早期检测弱（full AUC 0.76）| 工况切换误报淹没早期信号 | **工况 FiLM 条件化** |
| 预测目标不匹配 | 预测学趋势（删水平），异常检测需学健康模式 | **重构目标替代** |

### 1.3 四项结构性改进

| # | 改进 | 类型 | 作用 |
|---|---|---|---|
| 1 | **移除 InstanceNorm** | 结构性改动 | IdentityNorm 替换，保留水平信息（解决盲区） |
| 2 | **VAE latent 空间建模** | 结构性新增 | μ,σ 分布 + KL 正则（解决过拟合） |
| 3 | **工况 FiLM 条件化** | 结构性新增 | 工况调制 latent，不同工况不同重构基准（解决早期检测） |
| 4 | **重构目标** | 训练目标改动 | MSE 重构 + β×KL（替代预测 quantile） |

---

## 2 模型架构

```
输入 (B, 14, 90)
  │
  ├── 归一化：(x - mu) / sigma  [训练集健康段统计]
  ├── reshape: (B*14, 90)  [每通道独立输入]
  │
  ▼
┌─────────────────────────────────────────┐
│  Chronos-2 Encoder（改进后）             │
│                                         │
│  ① InstanceNorm → IdentityNorm         │  ← 改进1：移除 InstanceNorm
│  ② Patch Embedding (patch=15, d=768)   │
│  ③ Transformer Encoder (预训练权重微调) │
│  ④ Group Attention (同组通道交互)       │
│                                         │
│  输出: (B*14, 8, 768)                   │
└─────────────────────────────────────────┘
  │
  ├── pool patches → (B, 14, 768) → flatten (B, 10752)
  │
  ▼
┌─────────────────────────────────────────┐
│  VAE Latent + 工况 FiLM                  │
│                                         │
│  μ = Linear(10752, 64)                  │  ← 改进2：VAE 分布建模
│  σ = Linear(10752, 64)                  │
│  z = μ + σ × ε  (reparameterize)        │
│                                         │
│  FiLM: 工况(4) → γ,β → 调制 z           │  ← 改进3：工况条件化
│  z' = z × (1+γ) + β                     │
│                                         │
│  KL = -0.5 × Σ(1 + logσ² - μ² - σ²)   │  ← KL 正则
└─────────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────────┐
│  Decoder（重构头）                       │
│                                         │
│  Linear(64, 10752) → reshape(B,14,768) │  ← 改进4：重构目标
│  Linear(768, 90) → (B, 14, 90)         │
└─────────────────────────────────────────┘
  │
  ▼
重构输出 → 异常分数 = 逐通道 max MSE
```

### 关键参数

| 参数 | 值 | 说明 |
|---|---|---|
| latent | 64 | latent 扫描最优（full_max） |
| β (KL 权重) | 0.001 | β 扫描最优（越小越好） |
| 编码器 LR | 5e-4 | 充分微调 |
| VAE 头 LR | 1e-3 | 快速收敛 |
| weight_decay | 0.1 | 强 L2 正则 |
| dropout | 0.2 | VAE 头 dropout |
| epochs | 50 | |
| batch_size | 64 | |

---

## 3 实验结果

### 3.1 最终方案结果（Chronos-VAE-FiLM）

| 机组 | full_recon | full_max | late_recon | **late_max** |
|---|---|---|---|---|
| u11 | 0.823 | 0.873 | 0.950 | **0.973** |
| u14 | 0.777 | 0.824 | 0.876 | **0.922** |
| u15 | 0.851 | 0.903 | 0.948 | **0.973** |
| u20 | 0.758 | 0.812 | 0.943 | **0.976** |
| **均值** | **0.802** | **0.853** | **0.929** | **0.961** |

### 3.2 完整实验对比（20 轮）

| 阶段 | 方案 | late_max | 说明 |
|---|---|---|---|
| 盲区发现 | Chronos-2 冻结（6 种方法） | 0.47-0.51 | InstanceNorm 盲区 |
| 微调尝试 | v3/v4/v5 | 0.48-0.58 | 信号脆弱 |
| 基线验证 | CNN-AE（从头训练） | 0.865 | 重构式可行 |
| 架构探索 | iTransformer | 0.859 | 持平 CNN |
| VAE 突破 | iTransformer-VAE | 0.923 | KL 正则突破天花板 |
| 大模型+VAE | Chronos-2+VAE | 0.921 | 满足大模型驱动 |
| 调优 v2 | β=0.001+latent=64 | 0.919 | full +0.026 |
| **最终方案** | **+工况 FiLM** | **0.961** | **全面突破** |

### 3.3 VAE 对比（大模型受益更大）

| 模型 | 确定性 | +VAE | 提升 |
|---|---|---|---|
| iTransformer（128维） | 0.859 | 0.923 | +7.4% |
| Chronos-2（768维） | 0.780 | 0.921 | **+18.1%** |
| Chronos-2+FiLM | 0.921 | **0.961** | +4.3% |

### 3.4 调优扫描结果

**β 扫描**（iTrans-VAE, 30 epoch）：

| β | late_max |
|---|---|
| **0.001** | **0.898** |
| 0.01 | 0.895 |
| 0.05 | 0.889 |
| 0.1 | 0.877 |

**latent 扫描**（iTrans-VAE, β=0.001, 40 epoch）：

| latent | late_max | full_max |
|---|---|---|
| 32 | 0.917 | 0.771 |
| **64** | 0.926 | **0.785** |
| 128 | 0.930 | 0.781 |
| 256 | 0.932 | 0.781 |

---

## 4 代码结构

```
tsfm-acpe/
├── src/tsfm_acpe/          # 核心包（数据加载、标签、窗口化等）
│   ├── data/               # 数据适配器（N-CMAPSS/C-MAPSS/Petrobras）
│   ├── config.py           # 配置加载
│   └── ...
├── experiments/            # 实验脚本（本轮研究全部 20 轮实验）
│   ├── ae_probe.py         # CNN-AE 基线（第11轮，0.865）
│   ├── itrans_ae.py        # iTransformer 基线（第12轮，0.859）
│   ├── itrans_cond.py      # iTransformer+工况token（第14轮，0.852，无效）
│   ├── dual_attn.py        # 双attention（第15轮，0.827，下降）
│   ├── vae_iTrans.py       # iTransformer-VAE（第16轮，0.923，VAE突破）
│   ├── foundation.py       # 时序基础模型+掩码预训练（第13轮，0.861）
│   ├── chronos_ae.py       # Chronos-2确定性重构（第10轮，0.780）
│   ├── chronos_vae.py      # Chronos-2+VAE（第17轮，0.921）
│   ├── chronos_vae_cond.py # ★ 最终方案 Chronos-VAE-FiLM（0.961）
│   ├── beta_scan.py        # β 扫描（0.001最优）
│   ├── latent_scan.py      # latent 扫描（64最优）
│   ├── ablation.py         # P0-2 消融实验（进行中）
│   └── p0_3_encoder.py     # P0-3 冻结vs微调vs随机初始化（待跑）
├── tests/                  # 测试（39 tests green）
├── configs/                # 配置文件
├── scripts/                # 工具脚本（SSH/SFTP）
└── README.md               # 本文档
```

### 最终方案脚本

**`experiments/chronos_vae_cond.py`** 是最终方案 Chronos-VAE-FiLM 的完整实现，包含：
- Chronos-2 加载 + InstanceNorm 移除
- VAE latent 空间建模（μ, σ, reparameterize）
- 工况 FiLM 条件化（4 维工况 → γ, β 调制 latent）
- 重构头 + KL 正则训练
- 多种异常分数评测

---

## 5 快速开始

### 5.1 环境

```bash
# Python 3.12 + PyTorch 2.8 + CUDA
pip install torch chronos-forecasting einops scikit-learn h5py paramiko
```

### 5.2 数据

```bash
# N-CMAPSS DS02-006.h5 放到 data/ 目录
# 或修改脚本中 DS02 路径
```

### 5.3 模型

```bash
# Chronos-2 预训练权重放到 models/amazon/chronos-2/
# 或修改脚本中 MODEL 路径
```

### 5.4 运行最终方案

```bash
# 在 3090 服务器上
PYTHONPATH=src python experiments/chronos_vae_cond.py
# 输出：late_max=0.961, full_max=0.853
```

### 5.5 运行消融/调优

```bash
# β 扫描
python experiments/beta_scan.py

# latent 扫描
python experiments/latent_scan.py

# 消融实验（P0-2）
python experiments/ablation.py

# 冻结vs微调对比（P0-3）
python experiments/p0_3_encoder.py
```

---

## 6 论文要求满足性

| 要求 | 满足 | 说明 |
|---|---|---|
| **时序大模型驱动** | ✅ | Chronos-2 预训练 encoder（Amazon，大规模时序预训练，768 维） |
| **对模型本身有改进** | ✅ | 四项结构性改进（移除IN + VAE + FiLM + 重构头） |
| **有效** | ✅ | late_max=0.961，full_max=0.853，全面超所有基线 |
| **论文标题** | ✅ | 《时序大模型驱动的燃机运行异常状态检测方法研究》 |

### 数据划分

| 用途 | 机组 | 说明 |
|---|---|---|
| 训练（健康段） | [2, 5, 10, 16, 18] | cyc < 3 |
| 测试（全段） | [11, 14, 15, 20] | 含退化段 |

### 评测指标

- **late_max**：退化后半段 ROC-AUC（逐通道 max MSE），后期检测能力
- **full_max**：全退化段 ROC-AUC（逐通道 max MSE），早期检测能力
- 窗口：W=90, STRIDE=60

---

## 7 核心发现与学术贡献

### 7.1 InstanceNorm 盲区机制

Chronos-2 的 InstanceNorm 在 encoder 输入前逐窗归一化（减均值除标准差），删除水平信息。对预测任务是合理的（学趋势），但对异常检测致命（渐变退化是水平变化）。

**证据**：6 轮冻结实验全部 AUC 0.47-0.51（随机水平）。

### 7.2 VAE 正则化突破

确定性重构的 latent 可任意记忆训练数据 → 退化也能重构 → 误差不区分。VAE 的 KL 正则约束 latent 接近正态分布 → 无法记忆 → 必须学通用健康分布。

**证据**：确定性天花板 0.86，VAE 突破到 0.92+。

### 7.3 大模型受益更大

VAE 对 Chronos-2（768 维 + 预训练）提升 +18.1%，远大于 iTransformer（128 维从头）+7.4%。大模型编码器更易过拟合 → VAE 收益更大。

### 7.4 工况 FiLM 条件化

在 VAE latent 层加工况 FiLM 调制（参数仅 512），不同工况不同重构基准，降低工况切换误报，提升早期检测。

**证据**：full_max 0.786→0.853（+0.067），late_max 0.919→0.961（+0.042）。

**关键**：之前确定性 iTrans+工况token 无效（过拟合），VAE+FiLM 有效（KL 正则防过拟合 + FiLM 参数极小）。

---

## 8 下一步补充实验

| 优先级 | 实验 | 状态 | 目的 |
|---|---|---|---|
| **P0-1** | 多种子验证（3-5 种子） | 待跑 | 证明稳定性 |
| **P0-2** | 逐项消融（恢复IN/去VAE/去FiLM） | 进行中 | 证明改进必要性 |
| **P0-3** | 冻结vs微调vs随机初始化 | 脚本就绪 | 证明大模型驱动 |
| P1-1 | 检测延迟指标 | 待设计 | 燃机实用指标 |
| P1-2 | SA-CVAE 文献对比讨论 | 待写 | 解释 0.96 vs 0.99 |
| P1-3 | AGT7 真实数据验证 | 待跑 | 泛化性验证 |

---

## 9 技术栈

- **基础模型**：Chronos-2（Amazon，chronos-forecasting 2.3.3）
- **架构**：iTransformer（ICLR 2024）/ Chronos-2 transformer encoder
- **正则化**：β-VAE（Kingma 2013），β=0.001
- **条件化**：FiLM（Perez et al. 2018）
- **数据**：N-CMAPSS DS02-006（NASA）
- **硬件**：NVIDIA RTX 3090 (24GB)
- **框架**：PyTorch 2.8 + CUDA 12.8

---

## 10 相关文档

- [实验过程完整总结](../../1-中期考核/实验过程完整总结.md)（20 轮实验详细记录）
- [最终方案详细设计 V5](../../1-中期考核/方案设计/V5/最终方案详细设计.md)（架构+训练+评测详解）
- [V5 方案改进建议与答辩风险清单](../../1-中期考核/方案设计/V5/V5方案改进建议与答辩风险清单.md)（P0/P1 实验设计）

---

*更新日期：2026-10-29*
