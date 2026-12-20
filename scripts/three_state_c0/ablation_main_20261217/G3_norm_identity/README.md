# G3 输入归一化对照（逐窗标准化+恒等映射）

> 状态：**已完成**（2026-12-18，5/5 run 收敛无发散）。协议与检验族见上级 `PROTOCOL.md`（预注册 F3/F3b）。

- 实验臂：perwin+ID（--input-norm perwindow，输入侧逐窗逐通道标准化，编码器内部 IdentityNorm）；main 复用 E3 D_film、restoreIN 复用 v3 归档（t1 核验，仅晚段 AUC 可用）。
- 运行：5 run（1臂×5种子）；GPU0 s42/s456/s2024、GPU1 s123/s789；首两种子试跑预检全过后排队。
- 逐窗统计口径：**不恢复**，评分在逐窗标准化空间；工况向量仍用训练集全局统计量（一次只改输入侧标准化一个因素）；与内部 InstanceNorm 的区别=作用位置（输入 vs 内部表征）。

## 2×2 对照（晚段 AUC@max，均值±样本std，n=5）

| 输入侧 \ 内部 | IdentityNorm | InstanceNorm |
|---|---|---|
| 全局标准化 | **main 0.9831±0.0036** | restoreIN 0.8627±0.0069 |
| 逐窗标准化 | **perwin 0.5157±0.0017** | 原生路径（可选，未运行） |

## F3（auc_late，Holm3，全部 5/5 方向一致）

| 比较 | 均值差 | p_Holm | 显著 |
|---|---|---|---|
| main vs restoreIN | +0.1204 | 2.3e-7 | 是（与任务书 0.1204 一致） |
| main vs perwin | +0.4674 | 5.0e-9 | 是 |
| restoreIN vs perwin | +0.3470 | 1.1e-7 | 是 |

F3b（paper5_full@max_P99，单检验）：main vs perwin Δ+0.3185，p=2.8e-7 显著。

## 结论（任务书 §5.3 判读）

1. **内部恒等映射必要**：main≫restoreIN（+0.1204）。
2. **全局标准化独立必要**：固定内部 ID，输入侧全局→逐窗使晚段 AUC 从 0.983 塌至 0.516（近随机）——逐窗标准化移除窗级均值/尺度，而这些绝对量携带退化信息；两个因素各自独立必要，不合并归因。
3. perwin 工作点指标同步失效（F1 0.07–0.11，auc_full≈0.518）；排序与工作点指标均报告。
4. 原生路径（逐窗+IN）可选未运行：已有证据足够支撑上述结论，按任务书不作主表数据。

## 证据

- 每 run configs/logs/checkpoints(head)/raw_scores/per_seed 全套；预检 summary/trial_check_g3.json（5/5 ALL_OK）；标签与 E3 逐位一致（5/5 npz）。
- 统计 summary/g3_summary.json + g3_2x2_table.md（逐种子差值/t/df/p/Holm + 工作点表 + 信息保留机制说明）。
- restoreIN 核验件 summary/restoreIN_archive_verification.json（t1）。
- 复现：`p0_ncm.py --exp finetune --ep 300 --seed <s> --tag g3_perwin_s<s> --input-norm perwindow --out-dir <本目录>`（代码基线 f20acae）。
- checkpoints 仅 head；编码器权重不归档（磁盘约束），复现需重训。
