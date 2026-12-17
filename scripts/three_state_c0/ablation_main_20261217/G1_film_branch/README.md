# G1 FiLM 单支路消融

> 状态：**已完成**（2026-12-17，11 run 终态：9 收敛 + 2 发散如实记录）。协议与检验族见上级 `PROTOCOL.md`（预注册）。

- 实验臂：scale-only(--film-mode scale) / shift-only(--film-mode shift)；full 复用 e3_D_film 5 种子、noFiLM 复用 e3_A_none（s456 按 captain 批准以 BS64 补跑替换，原 BS8 仅敏感性）。
- 运行：新增 10 run（2臂×5种子）+ noFiLM s456 BS64 补跑 1 = 11 run。GPU0 scale / GPU1 shift；首种子 42 试跑预检通过后排队。
- 检验族：F1（full vs scale / full vs shift / scale vs shift，paper5_full@max_P99，Holm3）；F1aux（no vs full/scale/shift，Holm3）。

## 结果摘要（paper5_full@max_P99，均值±样本std）

| 臂 | mean±std(ddof1) | 可用n | 备注 |
|---|---|---|---|
| full | 0.9221±0.0093 | 5 | E3 npz 复算核对一致（任务书±0.0083 为 ddof0） |
| scale | 0.9100±0.0116 | 5 | 5/5 收敛 |
| shift | 0.9158±0.0071 | 4 | s42 ep73 发散(NaN)，如实记录 |
| no | 0.8773±0.0060 | 4 | s456 BS64 补跑 ep34 发散；原 BS8 归档值仅敏感性 |

- F1：full vs scale Δ+0.0121 p_Holm=0.217（4/5 种子 full>scale）；full vs shift Δ+0.0050(n=4) p_Holm=0.321；scale vs shift Δ-0.0106(n=4) p_Holm=0.159（0/4，shift 在全部共同种子更高）。**均未显著** → 不得写"双支路均独立必要"；单支路与完整 FiLM 接近，提示功能冗余。
- F1aux：no vs full Δ-0.0461(n=4) p_Holm=0.0154 **显著**（完整条件化通路有贡献）；no vs scale Δ-0.0330 p_Holm=0.066、no vs shift Δ-0.0381(n=3) p_Holm=0.066 不显著。
- 稳定性发现：shift-only s42 与 noFiLM s456(BS64) 发散——单支路/无调制在某些种子下训练不稳定，如实报告。
- 支路参数量：单支路 film=320（full=640 的一半）；训练后响应：scale γ_mean∈[-0.96,-0.43]（抑制型），shift δ_mean≈0、δ_std 0.40–0.74。详见 summary/g1_four_arm_table.md。

## 证据

- 每 run：configs/logs/checkpoints(head)/raw_scores(npz含units/wt/sq_half)/per_seed 全套；发散 run 存 per_seed/*.FAILED.json+log。
- 预检 summary/trial_check.json（9 收敛 run 全过）；标签与 E3 归档逐位一致（9/9 npz）。
- 统计 summary/g1_summary.json + g1_four_arm_table.md（含逐种子差值、t/df/p/Holm、listwise n、BS8 敏感性段）。
- 复现：`/root/miniconda3/bin/python .../p0_ncm.py --exp finetune --ep 300 --gpu <0|1> --seed <s> --tag g1_<arm>_s<s> --film-mode <scale|shift> --out-dir <本目录>`（代码基线 f20acae，分支 ablation-main-20261217）。
- checkpoints 仅 head（~8.5MB/run）；编码器权重不归档（磁盘约束），复现需按 config+seed 重训。
