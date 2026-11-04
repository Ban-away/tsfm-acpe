# 实验项目目录结构

## experiments/ — 实验脚本（按类别）

| 目录 | 内容 | 脚本数 |
|---|---|---|
| main/ | 主线训练+评测、基座模型实验 | 5 |
| ablation/ | 消融实验(V3修复版+旧V1) | 3 |
| baseline/ | 传统+DL基线 | 7 |
| cross_dataset/ | 跨数据集验证 | 4 |
| p0_gap/ | P0缺口实验(freeze/random_init) | 3 |
| utils/ | 工具脚本(延迟/种子/统计等) | 10 |

## results/ — 实验结果

| 目录 | 内容 | 文件数 |
|---|---|---|
| json/ablation_v3/ | V3消融结果(TN修复) | 2 |
| json/baseline/ | 基线结果 | 19 |
| json/cross_dataset/ | 跨数据集结果 | 6 |
| json/main/ | 主线+种子结果 | 13 |
| json/other/ | 延迟/WARMUP/留出集 | 3 |
| json/p0_gap/ | P0缺口实验结果 | 1 |
| json/tsfm/ | 基座模型结果 | 1 |
| logs/ablation/ | 消融训练日志 | 6 |
| logs/p0/ | P0实验日志 | 3 |
| logs/tsfm/ | 基座模型日志 | 4 |

## 关键脚本说明

- `main/chronos_universal_val.py` — 主线训练+评测(验证集协议)
- `ablation/ablation_unified_v2.py` — 统一消融V3(与主线代码级一致, TN修复)
- `p0_gap/p0_gap_experiment.py` — P0缺口实验(freeze/freeze_train/random_init)
- `utils/statistical_tests.py` — 统计显著性检验(C0 9种子vs基线)
- `main/corrected_ranking.py` — 综合得分后处理(8→5指标, 24→6组合)

## 服务器路径

服务器端整理后的完整目录: `/root/autodl-tmp/project/`
