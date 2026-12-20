# t16 匹配删窗参照 —— 核定标签重评分（区域 composite5@验证P99）

> 随机删窗seed20261219（INTERP109/EXTRAP299），G6一致旧标签+区域评测；归因G6区域留出 vs 匹配随机删。

## INTERP

| 臂 | n | 区域composite5 mean±std | 区域auc_late |
|---|---|---|---|
| full | 5 | 0.9101±0.0172 | 0.9844 |
| nofilm | 5 | 0.8772±0.0048 | 0.9679 |

full vs nofilm: n=5 Δ=+0.0329 t=3.447 p=0.0261

### INTERP G6−matched 归因（区域auc_late差，描述性）

| 臂 | 均值差 | 差std |
|---|---|---|
| full | -0.0004 | +0.0060 |
| nofilm | +0.0007 | +0.0039 |

## EXTRAP

| 臂 | n | 区域composite5 mean±std | 区域auc_late |
|---|---|---|---|
| full | 5 | 0.9583±0.0077 | 0.9973 |
| nofilm | 4 | 0.9150±0.0019 | 0.9818 |

full vs nofilm: n=4 Δ=+0.0452 t=12.046 p=0.0012

### EXTRAP G6−matched 归因（区域auc_late差，描述性）

| 臂 | 均值差 | 差std |
|---|---|---|
| full | -0.0007 | +0.0005 |
| nofilm | -0.0073 | +0.0182 |

> ≈0→G6效应主要来自数据减少；G6显著更低→未见工况分布变化额外损害。统计量范围差异见T16_PROTOCOL限制。