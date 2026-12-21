# 未完成原因清单（t11 交付准备，2026-12-19）

> 职责限定（captain 2026-12-19，用户明确）：论文由 Codex 负责；integrator 仅做结果汇总/统计复算/机器可读/复算入口/
> 论文表图对应表/归档校验/Gitee同步/交付验收/未完成原因清单。**不编辑、不编译、不提交论文 TeX 及图表。**

## 本批已纳入（已通过验收的完成组）

| 组 | 任务 | 状态 | 复算件 |
|---|---|---|---|
| G1-G4（核定标签权威口径） | t2-t5 + t10 + P0-A复核包 | 完成 | corrected/（rescored.csv 215行 diff=0；paired.csv 11项 diff=0；+符号+95%CI） |
| G1-G4（原标签历史口径） | t10 | 完成 | original_label/（t10复算件+符号+CI；不得与核定口径混排） |
| P1-A 严格健康协议 | t13 | 完成 | p1a/（15 arm_seeds+传统5法，逐项 diff≤1e-9） |
| P1-B 入口归一化 | t15 | 完成 | p1b/（composite5/auc_late 配对+符号+CI） |
| P1-C 事件级/在线稳定性 | t9 | 完成 | p1c/（事件计数1140项核对+summary 19键聚合核对，含机组等权/合并双口径） |

## 未纳入及原因

| 项 | 任务 | 原因 | 解除条件 |
|---|---|---|---|
| T16 匹配删窗参照（20run） | t16 | runner 进行中（claimed），未验收；本地已有部分同步件（19 configs/19 npz/20 per_seed），**不作为已验收结果纳入** | t16 完成验收后补核定口径统计+manifest |
| T18 逐点隔离协议（40run） | t18 | 任务 pending（本地 T18_pointwise 已有部分文件，属进行中/预置，未验收） | t18 完成验收 |
| P2 逐机组留一（LOO） | t17 | pending，未开始 | t17 完成验收 |
| AGTF30 跨平台复现 | t19 | pending，未开始 | t19 完成验收 |
| Figshare 地面燃机 | t20 | pending，未开始 | t20 完成验收 |
| N1 全子集内部独立评价 | t21 | pending（依赖 t13/t14/t18） | t21 完成验收 |
| N2 DS02向外迁移+E2核验 | t22 | pending（依赖 t13） | t22 完成验收 |
| t11 全量交付 | t11 | 依赖 t16-t22 未完成，调度未解锁 | 全部依赖完成后汇总交付（含 Gitee 同步） |
| G5/G6 统计并入 | t6/t8 | 已完成验收，但**不在 captain 本批指令清单**（G1-G4/P1-A/B/C/T16）；G6 已有核定标签重评分（t8） | captain 指令或 t11 全量汇总时并入 |
| P1B s2024 encoder.pt 归档 | — | ~~runner 正在同步~~ **已解决（20:11）**：同步完成后 --wait-stable 复验，P1B 39文件/2451.5MB ALL_OK；全部10组 manifest 双遍 md5 校验 ALL_OK | 已解除 |
| Gitee 同步 | t11 | 本批指令仅统计复算+归档校验+机器可读准备；同步随 t11 交付执行 | t11 解锁或 captain 另行指令 |

## 需 Codex 处理（只读核对发现，本人不写回 TeX）

1. **正文 L1758**：full-cnnae “Holm 校正 p=0.3750” 与预注册 P1A-F Holm2 复算值 **0.1944** 不符；0.3750 恰等于符号检验 p。请澄清口径（改数值或改表述）。其余 176 项数字核对一致（见 paper_table_figure_map.md）。
2. tab:selfcal-latency 标定阈值列、fig:sensor-onset、fig:detection-timeline 生成脚本输出：仅指针，请 Codex 复核。
3. P1-C 事件级/误报预算结果、G1 支路贡献图尚未入 TeX；机器可读件已备，是否写入由 Codex 决定（注意核定/原标签口径不得混排）。

## 口径限制（如实保留）

- restoreIN 无 raw npz、缺 PR-AUC：核定标签下无法重评 → F3 主族（main vs restoreIN）仅原标签历史口径可用；
  论文核定口径正文仅引用 main vs perwin（F3c/F3b_corrected）与 P1-B。旧 0.8627/0.9831 不得与核定 0.9836/0.5176 混排。
- G4 repr 臂 5/5 发散（n=0）：描述性保留；保守 Holm(3)（不可检验按 p=1）与可检验口径结论相同（均不显著），
  论文正文 L1852 已用保守口径 0.3710/0.9719（复算一致）。
- P1-A no 臂 s456 发散（n=4）；G1 shift s42、no s456（BS64补跑）发散；失败终态 FAILED.json 全部保留（含空哨兵分类入册）。
- 传统基线为确定性单次（seed0），仅描述性，不入配对检验族。