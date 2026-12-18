# G4 调制位置对照 —— 四位置汇总（paper5_full@max_P99）

> latent 复用 E3 D_film（G1 已 npz 核对）。等容量对照未做，结论限定当前实现。
> 发散记录：{"g4_repr_s42": {"diverged_epoch": 9}, "g4_repr_s123": {"diverged_epoch": 5}, "g4_repr_s456": {"diverged_epoch": 7}, "g4_repr_s789": {"diverged_epoch": 49}, "g4_repr_s2024": {"diverged_epoch": 36}}；降级描述性臂：['repr']

| 位置 | 42 | 123 | 456 | 789 | 2024 | mean±std(ddof1, 可用n) |
|---|---|---|---|---|---|---|
| latent | 0.9272 | 0.9087 | 0.9166 | 0.9316 | 0.9263 | 0.9221±0.0093 (n=5) |
| concat | 0.9272 | 0.9086 | 0.9083 | 0.9109 | 0.8954 | 0.9101±0.0113 (n=5) |
| repr | DIV | DIV | DIV | DIV | DIV | NA |
| resid | 0.9174 | 0.9205 | 0.9207 | 0.9199 | 0.9084 | 0.9174±0.0052 (n=5) |

## F4 主族 / F4aux 辅助族（Holm3，listwise）

| 族 | 比较 | n | 均值差 | 差std | t | p原始 | p_Holm | 显著 | a>b |
|---|---|---|---|---|---|---|---|---|---|
| F4 | latent vs concat | 5 | +0.0120 | 0.0135 | 1.984 | 0.1183 | 0.2366 | 否 | 4/5 |
| F4 | latent vs repr | 0 | — | — | — | — | — | — | 0/0 |
| F4 | latent vs resid | 5 | +0.0047 | 0.0122 | 0.862 | 0.4373 | 0.4373 | 否 | 3/5 |
| F4aux | concat vs repr | 0 | — | — | — | — | — | — | 0/0 |
| F4aux | concat vs resid | 5 | -0.0073 | 0.0097 | -1.677 | 0.1688 | 0.1688 | 否 | 1/5 |
| F4aux | repr vs resid | 0 | — | — | — | — | — | — | 0/0 |

## 参数量与开销（新run）

| run | 位置 | head参数 | 位置模块参数 | film参数 | 训练(s) | 评测推理(s) |
|---|---|---|---|---|---|---|
| g4_concat_s42 | input-concat | 2515260 | 0 | 640 | 4727 | 97.8 |
| g4_resid_s42 | output-residual | 2122044 | 4200 | 640 | 3547 | 72.5 |
| g4_concat_s123 | input-concat | 2515260 | 0 | 640 | 4743 | 97.9 |
| g4_resid_s123 | output-residual | 2122044 | 4200 | 640 | 3541 | 72.4 |
| g4_concat_s456 | input-concat | 2515260 | 0 | 640 | 4741 | 97.5 |
| g4_resid_s456 | output-residual | 2122044 | 4200 | 640 | 3543 | 72.2 |
| g4_concat_s789 | input-concat | 2515260 | 0 | 640 | 4734 | 97.7 |
| g4_resid_s789 | output-residual | 2122044 | 4200 | 640 | 3546 | 72.3 |
| g4_concat_s2024 | input-concat | 2515260 | 0 | 640 | 4724 | 97.3 |
| g4_resid_s2024 | output-residual | 2122044 | 4200 | 640 | 3544 | 72.1 |

## cc 参考臂（head-concat + head_clip=true，混杂，不入检验族）

| seed | paper5_full | auc_late | head_clip |
|---|---|---|---|
| 42 | 0.9100 | 0.9761 | True |
| 123 | 0.9116 | 0.9770 | True |
| 456 | 0.9123 | 0.9774 | True |
| 789 | 0.8946 | 0.9708 | True |
| 2024 | 0.9146 | 0.9771 | True |

> input-concat 接口适配：Chronos-2 通道无关，14→18 通道（工况4维窗内恒定广播），重构目标仍14传感通道；
> output-residual 作用于标准化输出空间（非反标准化量测）；各臂工况覆盖相同、无未来信息。