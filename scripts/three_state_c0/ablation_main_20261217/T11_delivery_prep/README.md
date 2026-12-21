# T11 交付准备（已完成组：G1-G4 / P1-A / P1-B / P1-C）

> integrator，2026-12-19，依 captain 职责限定指令（论文由 Codex 负责；本目录**不含任何 TeX 编辑/编译产物**）。
> 本目录为 t11 全量交付的准备件：统计复算、机器可读结果、复算入口、论文表图对应表（只读核对）、归档 manifest+md5、未完成原因清单。

## 口径（关键，先读）

- **论文权威口径 = P0-A 核定标签（v2）重评分**：`04_实验结果汇总/DS02_标签与基线复核_20261218/windows.csv` + audit.py 方法。
  本目录由 raw npz + windows.csv **独立复算**，与复核包 rescored.csv（215行）/paired.csv（11项）逐项差 **0.0**。
- **原标签（t10）= 历史口径**：`original_label/` 与 `../T10_stats_recompute/`。0.9221（原）与 0.9231（核定）不得混排（P0A 报告§5）。
- P1-A/P1-B 的 npz 本身即 v2 标签 + strict-stats（仅1715训练窗、float64总体std+1e-6、冻结哈希 f6461bb9…）；P1-C 复用 P1-A npz。
- 统计单位=种子；配对 t 双侧 + **精确符号检验** + **95%CI**（t 分布，ddof=1）；族内 Holm；发散 listwise 剔除显式报告 n；
  机组等权（4机组均值）与合并窗口双口径并报。失败终态保留，不补造。
- P1-A 的 `composite5` 与 `paper5_full` 同式：(F1+AP_full+AUC_late+Precision+(1−FPR))/5。

## 目录

| 路径 | 内容 |
|---|---|
| `t11_prep_stats.py` | 复算入口（A核定重算/B原标签扩展/C P1-A/D P1-B/E P1-C/F机器可读；exit 0=ALL_OK） |
| `corrected/` | **权威**：corrected_arms.json（臂聚合+机组等权+CI）、corrected_paired.json（F1/F1aux/F2/F4+符号+CI+补充F3c/F3b_corrected）、corrected_per_seed.csv（215行） |
| `original_label/` | G1-G4 原标签扩展（历史；t10复算件+符号+CI） |
| `p1a/ p1b/ p1c/` | 各组复算与核验（P1-C 含事件计数1140项核对、summary 19键聚合、FA机组等权/合并双口径） |
| `machine_readable/` | results_long.csv（407行）/ comparisons.csv（17项，含符号+CI+Holm）/ arms_summary.csv |
| `t11_prep_verification.json` | 全部核验与问题清单（ALL_OK） |
| `t11_paper_map.py` → `paper_table_figure_map.md` | 论文表图对应表：187项只读核对（176一致/1不一致待Codex澄清/指针若干），TeX 未写回 |
| `t11_manifest.py` → `manifests/` | 逐组 manifest+md5 双遍校验（G1-G4/P1A/P1B/P1C/T10/E3复用源/DS02复核包；FAILED与.bak全入册分类） |
| `pending_reasons.md` | 未完成原因清单（T16/T17-T22/t11依赖/G5G6批次/P1B同步中/Gitee随t11） |

## 复现

```bat
python t11_prep_stats.py          :: 统计复算+机器可读（exit 0=ALL_OK）
python t11_paper_map.py           :: 论文表图对应表（只读TeX）
python t11_manifest.py            :: 全部组 manifest+md5 双遍校验
python t11_manifest.py P1B_entry --wait-stable   :: 归档同步进行中时等待稳定后复验单组
```

## 本批要点（复算确认）

- 核定口径 G1-G4：full 0.9231±0.0093；F1 全不显著（p_Holm 0.2158/0.3424/0.1502）；F1aux full-no Δ+0.046263 p_Holm=0.01684 显著（符号p=0.125）；
  F2 全不显著（0.1608/0.9148/0.3652）；F4 可检验全不显著（0.2473/0.4859；保守Holm3=0.3710/0.9719 与论文L1852一致）。
- 核定口径 G3：full 晚段AUC 0.9836±0.0036 vs perwin 0.5176±0.0016（Δ+0.466014 p=1.47e-9）；paper5_full Δ+0.324292 p=2.28e-7。
  restoreIN 核定口径不可用（无npz）→ 仅历史口径。
- P1-A：full 0.9176±0.0207 / no 0.8798±0.0046(n4) / cnnae 0.8954±0.0189；P1A-F Holm2 0.0841/0.1944 均不显著。
  **论文L1758写0.3750（=符号p）与Holm复算0.1944不符 → 待Codex澄清**。
- P1-B：ID−IN composite5 Δ+0.134515 CI[+0.1068,+0.1622] p=0.000175 符号p=0.0625；晚段AUC Δ+0.095904 p=7.16e-5。
- P1-C：事件计数/FA率/延迟/聚合全部核对一致；全局P99下无臂达误报预算（≤1次/100健康h）；机组等权与合并FA率双口径已入机器可读。

## 限制

- 本批不含 G5/G6（不在 captain 清单）与 T16/T17-T22（未完成）；t11 全量交付待依赖解锁。
- Gitee 同步随 t11 交付执行（本批仅本地准备件）。
- 论文 TeX 只读核对，未写回、未编译（Codex 职责）。