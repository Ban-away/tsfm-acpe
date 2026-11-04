# TSFM-ACPE · Chronos-VAE-FiLM

## 时序大模型驱动的燃机运行异常状态检测方法研究

> **方案名称**：Chronos-VAE-FiLM（Chronos-2 时序大模型 + VAE latent 正则 + 工况 FiLM 条件化 + 重构目标）
> **核心配置**：C0 = combo_mae_lr5e-3（EP=300, MAE, lr_head=5e-3, gc=1.0, 全解冻, IdentityNorm, VAE+FiLM）
> **验证数据**：N-CMAPSS DS02-006（NASA 涡扇发动机仿真，14传感器+4工况，渐变退化）
> **最终结果**：综合得分 **0.901**，F1=**0.890**，AUC(late)=**0.986**，FPR=12.9%，9种子F1=0.872±0.017

---

## 1 方案概述

基于 Chronos-2 时序大模型预训练编码器（全解冻微调），通过**四项结构性改进**实现燃机渐变退化异常检测：

| # | 改进 | 问题发现 | 解决方案 | 消融验证 |
|---|---|---|---|---|
| 1 | 移除 InstanceNorm | Chronos-2 的 IN 在编码器前删除水平信息（AUC 0.47-0.51） | 替换为 IdentityNorm | **-0.177**（最关键） |
| 2 | VAE latent 正则 | 确定性重构存在过拟合天花板 | μ,σ 分布 + KL 正则 + reparameterize | -0.010（F1降0.037） |
| 3 | 工况 FiLM 条件化 | 不同工况下传感器基线不同 | 工况(4维)→γ,β→z'=z×(1+γ)+β | **-0.070** |
| 4 | 重构目标 | 预测式输出不适合直接用于异常检测 | MAE 重构原始输入 | -0.002 |

### 大模型驱动验证（P0缺口实验，C0协议）

| 配置 | 综合 | AUC(late) | 说明 |
|---|---|---|---|
| **C0（微调预训练）** | **0.892** | **0.986** | 最优 |
| freeze（冻结,eval） | 0.858 | 0.965 | 标准迁移学习 |
| random_init（随机初始化） | 0.476 | 0.451 | AUC≈0.45接近随机 |

**结论**：random_init(AUC=0.45) << freeze(0.965) < fine-tune(0.986)。预训练权重至关重要，微调进一步提升。

---

## 2 最终结果

### C0 最终指标（seed=42, 验证集协议, max_P99）

| 指标 | 值 |
|---|---|
| 综合得分(5指标) | **0.901** |
| F1 | 0.890 |
| AUC(late) | 0.986 |
| AUC(full) | 0.904 |
| 精确率 | 94.0% |
| 召回率 | 84.5% |
| 误报率(FPR) | 12.9% |
| 准确率 | 85.3% |

### 消融实验（V3修复版，TN验证正确）

| 配置 | 综合5 | F1 | vs full | 结论 |
|---|---|---|---|---|
| **full** | **0.901** | **0.890** | — | 最优（=C0） |
| noRecon | 0.899 | 0.860 | -0.002 | 重构略优于预测 |
| noVAE | 0.891 | 0.853 | -0.010 | VAE有小贡献 |
| noFiLM | 0.831 | 0.807 | -0.070 | FiLM重要 |
| restoreIN | 0.724 | 0.712 | -0.177 | InstanceNorm最关键 |

### 基线对比

| 方法 | 综合 | F1 | AUC(late) | vs Chronos-2 |
|---|---|---|---|---|
| **Chronos-2(本文)** | **0.901** | **0.890** | **0.986** | — |
| Moirai(基座模型) | 0.829 | 0.847 | 0.968 | -0.072 |
| MOMENT(基座模型) | 0.710 | 0.698 | 0.856 | -0.191 |
| CNN-AE(DL基线) | 0.696 | 0.555 | 0.790 | -0.205 |
| KNN(传统基线) | 0.656 | 0.502 | 0.726 | -0.245 |

所有基线对比 p<0.001(***), 高度显著。

---

## 3 目录结构

```
tsfm-acpe/
├── experiments/               实验脚本（按类别）
│   ├── README.md              脚本目录说明
│   ├── main/                  主线训练+基座模型(5个)
│   ├── ablation/              消融实验V3修复版+旧V1(3个)
│   ├── baseline/              传统+DL基线(7个)
│   ├── cross_dataset/         跨数据集验证(4个)
│   ├── p0_gap/                P0缺口实验+自动衔接(3个)
│   └── utils/                 工具脚本(10个)
│
├── results/                   实验结果（按类别）
│   ├── json/                  45个JSON结果文件
│   │   ├── ablation_v3/       V3消融结果(TN修复)
│   │   ├── baseline/          基线结果
│   │   ├── cross_dataset/     跨数据集结果
│   │   ├── main/              主线+种子结果
│   │   ├── other/             延迟/WARMUP/留出集
│   │   ├── p0_gap/            P0缺口实验结果
│   │   └── tsfm/              基座模型结果
│   └── logs/                  13个训练日志
│       ├── ablation/
│       ├── p0/
│       └── tsfm/
│
├── docs/V5/                   方案文档+图表+实验数据
│   ├── 最终方案详细设计.md      V5.3 方案设计
│   ├── 实验过程完整总结.md      17章 130+次训练完整记录
│   ├── 实验结论与有效性证明.md   有效性/可行性/优越性证明
│   ├── 待验证任务清单.md        22项任务完成状态
│   ├── 实验过程详细记录.md      第一~十二阶段详细记录
│   ├── 图表索引.md             44张图表分类索引
│   ├── 图表/                  44张图表(13个分类目录)
│   └── 实验数据/               all_experiment_data.json等
│
├── src/tsfm_acpe/             tsfm_acpe 核心包
│   ├── config.py              配置加载
│   ├── data/                  数据适配器(N-CMAPSS/C-MAPSS/Petrobras)
│   └── ...
│
├── configs/                   实验配置YAML
├── scripts/                   部署/运维脚本
└── tests/                     单元测试
```

---

## 4 评测协议

| 项目 | 规格 |
|---|---|
| 数据划分 | 训练[2,5,10,16,18]健康段80%训练+20%验证；测试[11,14,15,20]全段 |
| 阈值来源 | 验证集 P85/P90/P93/P95/P97/P99（6种百分位） |
| 分数类型 | 固定 max 分数（96%一致） |
| 综合得分 | (AUC_late + AUC_full + F1 + acc + (1-FPR)) / 5 |
| 测试集评估 | 仅 C0 最终配置评估一次 |
| 种子 | 配置选择 seed=42；稳定性验证 9种子 |

---

## 5 关键发现

1. **水平盲区发现**：Chronos-2 的 InstanceNorm 在编码器前删除水平信息，导致检测盲区（AUC 0.47-0.51）
2. **范式匹配证伪**：预测式预训练(Chronos-2, 0.901) > 掩码重构预训练(Moirai, 0.829 / MOMENT, 0.710)
3. **EP 饱和效应**：EP=300(0.901) > EP=400(0.898) > EP=500(0.833)，EP=400与所有变量负交互
4. **多变量组合负交互**：9个三变量组合全部低于单变量最优
5. **预训练至关重要**：random_init AUC=0.451接近随机，预训练权重是方案基础

---

## 6 复现指南

### 环境

```
Python 3.12, PyTorch 2.8, CUDA 12.8
chronos-forecasting 2.3.3.dev0
GPU: NVIDIA RTX 3090 (24GB)
```

### 关键脚本

```bash
# 主线训练+评测（验证集协议）
python experiments/main/chronos_universal_val.py --gpu 0 --configs combo_mae_lr5e-3

# 消融实验（V3修复版，与主线代码级一致）
python experiments/ablation/ablation_unified_v2.py --gpu 0 --ablations full,noVAE,noFiLM,restoreIN,noRecon

# P0缺口实验（大模型驱动验证）
python experiments/p0_gap/p0_gap_experiment.py --gpu 0 --exp freeze
python experiments/p0_gap/p0_gap_experiment.py --gpu 1 --exp random_init

# 统计显著性检验
python experiments/utils/statistical_tests.py
```

### 数据

- N-CMAPSS DS02-006: `/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5`
- Chronos-2 模型: `/root/autodl-tmp/models/amazon/chronos-2`

---

## 7 实验统计

| 统计项 | 数量 |
|---|---|
| 总训练次数 | 130+ |
| 数据集 | 10个（8 N-CMAPSS + C-MAPSS FD001/FD004） |
| 对比方法 | 14种（7传统 + 4DL + 3基座模型） |
| 消融配置 | 5个（V3修复版） |
| P0缺口实验 | 3个（freeze/freeze_train/random_init） |
| 种子验证 | 9种子 |
| 统计检验 | 70个t检验（14基线×5指标），全部p<0.001 |
| 图表 | 44张（13个分类） |
| 结果JSON | 45个 |
| 实验脚本 | 32个 |

---

## 8 Gitee

- 仓库：`wei-xiaowei_1/tsfm-acpe`
- 分支：`experiment-minimal-verify`（实验验证分支）/ `main`（主分支）
- 最新commit：c86d3f9

---

*Copyright © 2026 · 西北工业大学 · 毕业论文研究*
