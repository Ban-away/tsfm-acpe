# G2 严格变分消融

> 状态：**已完成**（2026-12-17，10/10 run 收敛，无发散）。协议与检验族见上级 `PROTOCOL.md`（预注册 F2）。

- 实验臂：deterministic(--vae-mode deterministic, z=μ, KL=0) / sample-noKL(--vae-mode sample_nokl, 采样, KL=0)；全臂 head_clip=false；full VAE 复用 e3_D_film 5 种子（G1 已 npz 复算核对）。
- 运行：10 run（2臂×5种子），GPU0 det / GPU1 sampnokl；首种子 42 试跑预检全过后排队。
- 严格性核验：KL_WEIGHT=0 且不连入损失图（单测+config）；旧 noVAE（lv=0→KL=0.5‖μ‖²、head_clip=true）为历史混杂口径，不入主表。

## 结果（paper5_full@max_P99，均值±样本std，n=5）

| 臂 | mean±std(ddof1) |
|---|---|
| full | 0.9221±0.0093 |
| det | 0.9053±0.0153 |
| sampnokl | 0.9211±0.0205 |

F2（Holm3）：full vs det Δ+0.0168 p=0.150（4/5）；full vs sampnokl Δ+0.0009 p=0.878（1/5）；det vs sampnokl Δ-0.0159 p=0.360（1/5）。**全不显著**。

**结论（按任务书§4.3）**：变分组件增益小且不显著 → 写为**辅助正则**，不作为主要创新来源。采样+无KL 与 full VAE 几乎等效（Δ0.0009）→ KL 约束本身贡献极小；det 略低但不显著。

## 后验收缩（验证集，训练后）

- det：logvar_mean≈0（to_logvar 无梯度，σ≈1.0，仅诊断）。
- sampnokl：logvar_mean −11.9~−13.5，post_sigma 0.0022~0.0065 → **无 KL 约束时采样方差塌缩**，采样近似退化为确定性；解释其与 full 等效。
- full(E3)：KL 参与损失，后验受正则（对照 G1 归档 posterior：logvar≈−7，σ≈0.08 量级）。

## 证据

- 每 run configs/logs/checkpoints(head)/raw_scores/per_seed 全套；预检 summary/trial_check_g2.json（10/10 ALL_OK）；标签与 E3 逐位一致（10/10 npz）。
- 统计 summary/g2_summary.json + g2_three_arm_table.md（逐种子差值/t/df/p/Holm + 后验表）。
- 复现：`p0_ncm.py --exp finetune --ep 300 --seed <s> --tag g2_<det|sampnokl>_s<s> --vae-mode <deterministic|sample_nokl> --out-dir <本目录>`（代码基线 f20acae）。
- checkpoints 仅 head；编码器权重不归档（磁盘约束），复现需重训。
