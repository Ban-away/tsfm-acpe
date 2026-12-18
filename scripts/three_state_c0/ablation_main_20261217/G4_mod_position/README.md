# G4 调制位置对照

> 状态：**已完成**（2026-12-18，15 run 终态：10 收敛 + repr 臂 5/5 发散如实记录）。协议与检验族见上级 `PROTOCOL.md`（预注册 F4/F4aux）。

- 实验臂：input-concat（14→18 通道，工况窗内恒定，通道无关接口，重构目标仍 14 传感通道）/ repr-film（编码器输出 768 维表征 FiLM）/ output-residual（解码输出+工况残差 R(c)，**作用于标准化输出空间**）；latent-FiLM 复用 E3 D_film。
- 运行：15 run（3 位置×5 种子）；GPU0 concat、GPU1 repr→resid；首种子试跑+门控排队。
- 各臂工况覆盖相同（窗均值 4 维、全局标准化、无未来信息）；head_clip=false；full VAE。
- **等容量对照未做 → 结论限定当前实现**（任务书§6.3）。

## 结果（paper5_full@max_P99，均值±样本std）

| 位置 | mean±std(ddof1) | n | 稳定性 |
|---|---|---|---|
| latent（复用） | 0.9221±0.0093 | 5 | 5/5 收敛 |
| input-concat | 0.9101±0.0113 | 5 | 5/5 收敛 |
| output-residual | 0.9174±0.0052 | 5 | 5/5 收敛 |
| repr-film | NA | 0 | **5/5 早期发散**（ep 5/7/9/36/49，loss 爆炸）→ 降级描述性 |

- F4（Holm3）：latent vs concat Δ+0.0120 p=0.237（4/5）；latent vs resid Δ+0.0047 p=0.437（3/5）；latent vs repr n=0 仅描述。**均不显著**。
- F4aux：concat vs resid Δ-0.0073 p=0.169（resid 在 4/5 种子更高）；含 repr 比较 n=0。
- **稳定性结论（§6.3 核心）**：768 维表征级 FiLM 在 head 不裁剪主协议下普遍不稳定（5/5 发散）；latent 64 维瓶颈后调制 5/5 稳定。调制位置的选择不仅是性能问题，更是训练稳定性问题。
- 性能结论限定：当前实现下 latent 未显著优于 concat/resid；不得写"隐空间位置普遍最优"。

## 参数量与开销

| 位置 | head参数 | 位置模块参数 | 训练(s) | 评测推理(s) |
|---|---|---|---|---|
| latent | 2122044 | 0（film 640 含于 head） | ~3545 | ~72 |
| input-concat | 2515260（ns=18） | 0 | ~4734（+34%） | ~97.7（+35%） |
| output-residual | 2122044 | 4200 | ~3545 | ~72 |
| repr-film | 2122044 | 7680 | 发散（ep5–49） | — |

- cc 参考臂（head-concat+head_clip=true，混杂）：0.8946–0.9146，不入检验族，表注混杂。

## 证据

- 每 run configs/logs/checkpoints(head)/raw_scores/per_seed 全套；repr 5 个 FAILED.json+loss 曲线保留。
- 预检 summary/trial_check_g4.json（10/10 ALL_OK）；标签与 E3 逐位一致（10/10 npz）。
- 统计 summary/g4_summary.json + g4_position_table.md（逐种子差值/t/df/p/Holm + 参数量/开销 + cc 参考）。
- 复现：`p0_ncm.py --exp finetune --ep 300 --seed <s> --tag g4_<arm>_s<s> --mod-position <input-concat|repr-film|output-residual> --out-dir <本目录>`（代码基线 f2117ce）。
- checkpoints 仅 head（concat ~10MB，其余 ~8.5MB）；编码器权重不归档，复现需重训。
