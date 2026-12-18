# G1–G4 全臂总览（t10 独立复算；主指标 paper5_full@max_P99，restoreIN 仅 auc_late@max）

| 组 | 臂 | 指标 | 来源 | n | mean | std(ddof1) | std(ddof0) | 备注 |
|---|---|---|---|---|---|---|---|---|
| G1 | full | paper5_full | E3 D_film复用(npz复算) | 5 | 0.9221 | 0.0093 | 0.0083 |  |
| G1 | scale | paper5_full | 新run(npz复算) | 5 | 0.9100 | 0.0116 | 0.0103 |  |
| G1 | shift | paper5_full | 新run(npz复算) | 4 | 0.9158 | 0.0071 | 0.0061 |  |
| G1 | no | paper5_full | E3 A_none复用+BS64补跑 | 4 | 0.8773 | 0.0060 | 0.0052 |  |
| G2 | full | paper5_full | E3 D_film复用(npz复算) | 5 | 0.9221 | 0.0093 | 0.0083 |  |
| G2 | det | paper5_full | 新run(npz复算) | 5 | 0.9053 | 0.0153 | 0.0137 |  |
| G2 | sampnokl | paper5_full | 新run(npz复算) | 5 | 0.9211 | 0.0205 | 0.0183 |  |
| G3 | main | paper5_full | E3 D_film复用(npz复算) | 5 | 0.9221 | 0.0093 | 0.0083 |  |
| G3 | restoreIN | auc_late | v3归档(仅auc_late) | 5 | 0.8627 | 0.0069 | 0.0062 | 仅auc_late（缺PR-AUC无npz） |
| G3 | perwin | paper5_full | 新run(npz复算) | 5 | 0.6036 | 0.0016 | 0.0015 |  |
| G4 | latent | paper5_full | E3 D_film复用(npz复算) | 5 | 0.9221 | 0.0093 | 0.0083 |  |
| G4 | concat | paper5_full | 新run(npz复算) | 5 | 0.9101 | 0.0113 | 0.0101 |  |
| G4 | repr | paper5_full | 新run(发散,FAILED记录) | 0 | — | — | — | 发散降级描述性 |
| G4 | resid | paper5_full | 新run(npz复算) | 5 | 0.9174 | 0.0052 | 0.0046 |  |

## 检验族结论速览（族内Holm，α=0.05）

| 族 | 比较 | n | Δ均值 | p_Holm | 显著 |
|---|---|---|---|---|---|
| F1 | full vs scale | 5 | +0.0121 | 0.2174 | 否 |
| F1 | full vs shift | 4 | +0.0050 | 0.3208 | 否 |
| F1 | scale vs shift | 4 | -0.0106 | 0.1591 | 否 |
| F1aux | no vs full | 4 | -0.0461 | 0.01542 | 是 |
| F1aux | no vs scale | 4 | -0.0330 | 0.0658 | 否 |
| F1aux | no vs shift | 3 | -0.0381 | 0.0658 | 否 |
| F2 | full vs det | 5 | +0.0168 | 0.1505 | 否 |
| F2 | full vs sampnokl | 5 | +0.0009 | 0.8783 | 否 |
| F2 | det vs sampnokl | 5 | -0.0159 | 0.3599 | 否 |
| F3 | main vs restoreIN | 5 | +0.1204 | 2.266e-07 | 是 |
| F3 | main vs perwin | 5 | +0.4674 | 4.955e-09 | 是 |
| F3 | restoreIN vs perwin | 5 | +0.3470 | 1.076e-07 | 是 |
| F3b | main vs perwin | 5 | +0.3185 | 2.816e-07 | 是 |
| F4 | latent vs concat | 5 | +0.0120 | 0.2366 | 否 |
| F4 | latent vs repr | 0 | — | — | —(n=0描述性) |
| F4 | latent vs resid | 5 | +0.0047 | 0.4373 | 否 |
| F4aux | concat vs repr | 0 | — | — | —(n=0描述性) |
| F4aux | concat vs resid | 5 | -0.0073 | 0.1688 | 否 |
| F4aux | repr vs resid | 0 | — | — | —(n=0描述性) |

> 口径：std一律样本std(ddof1)并附ddof0；历史归档±为ddof0（restoreIN 0.8627±0.0062、full 0.9221±0.0083）。
> 差值由未舍入值计算；发散种子listwise剔除并显式报告n；图表只由本目录 recomputed summary 生成。