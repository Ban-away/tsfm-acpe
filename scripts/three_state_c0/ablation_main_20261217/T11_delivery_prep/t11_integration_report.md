# t11 整合交付报告（全量完成实验：结果汇总/统计/归档/Gitee）

> integrator，2026-12-21 17:2x。论文由 Codex 负责——本整合不编辑/不编译 TeX、不画图、不覆盖 manuscript。CPU 工作未占 GPU。
> 注：t11 任务记录仍被 t17/t19/t20/t21 状态阻塞（已报 captain 更新）；本报告为整合准备件，t11 解锁后正式收尾。

## ① 全量结果汇总与完整性

**清点范围**（全部完成实验组）：G1-G6 / P1A / P1B / P1C / T16 / T17(训练15/15+补评5折) / T18 / T19_AGTF30(9成功+1失败) /
T19_unit_holdout(10/10, s42) / T20_MUSE(12项) / T21_N1(4) + noncross round1-6 / T22(45评+2rng验证) / 诊断 DS04_456_diag(t25) + G4_repr_diag(t26) / T24 八数据集三分析。

- **服务器↔本地逐件 SHA256 双端核验**：服务器 2438 件（29.60GB，滚动归档后余量）+ 脚本 332 件；
  一致 2211，本轮增量同步 228 件（226 一次通过 + 2 个活文件重取后稳定），**0 失败**。
- **本地归档**：实验组 2604+ 件 **100.66GB**（含滚动归档取回的全部大权重）；全量清单 3314 件 101.16GB（含工作件）。
- **本轮补齐**：T17 leave5_s123 全套（config/npz/per_seed/p1a_eval/encoder 477992475B/head 8493989B/log）+ supplement_eval（初轮16件，扩展后全量48件见§⑥）
  + T17 终态日志/调度记录 + 各组 ckpt_archived 标记 + round1-6 放行/隔离文件 + T19_unit_holdout 标记 + 根级监控日志 + 新脚本。
- **T17 旁路留存**（13:54）：12 件 outer.log/schedule.log 服务器+本地双份 SHA256 固定；OOM exit1×10 证据在案；
  后续 leave16_s42 活日志再被截断（156B），留存件（4727B）保全了完整内容——旁路机制有效。
- **诊断/恢复原件**（t30）：250 件 3.51GB 逐件 SHA 通过（DS04_456_diag 210 / G4_repr_diag 6 / channel_recovery 34）。
- **失败终态**：21 份非空 FAILED 全部保留登记（t11_failed_registry.csv），不用零分不补造。

## ② 统计汇总（full_integration/）

- `t11_full_stats_aggregate.json` + `t11_runs_long.csv`（357 run 记录）：25 组×臂 mean/std(ddof1)/n/有效种子 + 组内细分
  （数据集/留出机组/变体×臂）+ 完成率；正式配对 Holm 族以各组预注册 summary 为准（official_summary_ref 指向），不重定义检验族。
- **T17 留出机泛化（补评 leaveout_eval.composite5，s42，grid_match 全 True）**：
  leave2 **0.8803** / leave5 0.9403 / leave10 0.9366 / leave16 0.9246 / leave18 **0.9502**（与 Codex 区间一致）；
  训练集测试口径 3 种子均值：leave2 0.9056 / leave5 0.9406 / leave10 0.9266 / leave16 0.9290 / leave18 0.9070（两口径分别标注）。
- **发散保留清单**（本轮点名核对）：DS02 no123(round3) / DS03 no456(round6, ep65) / DS04 no456(round2, 另 full_s456 亦 FAILED) /
  DS06 no789(round6, ep92) / DS08c no42(round4) —— FAILED+outer_exit 均在案；共同有效种子完成率见各组 completion_rate 与 arm_stats.seeds
  （如 round6 DS03 no n=3/4、DS06 no n=3/4；T24 DS04 有效种子 42/123/789/2024 n_pairs=4）。
- **T24 八数据集三分析**（引用 Codex 复核包，不重做）：fixed_fpr_detail 1980 行 / p99_detail 396 行 / gains_detail 1026 行 + summary + 逐数据集 verification。
  **早段异质性三分**（报告 L290-292 原文口径）：DS04 早段全程≈0；DS03 早段≥3% 主导（3% 早段增益 44.04pp>晚段 16.85pp）；
  DS02/DS01/05/06/08a 早段高 FPR 端改善（3%≤1.2pp，5% 升至 4.6–7.5pp；DS08a 1% 早段 −0.03pp 保留）。
  论文须分数据集表述，禁跨数据集合并或一概而论。
- G1-G4 论文权威口径 = 核定标签重评分（T11_delivery_prep/corrected/，rescored/paired diff=0）；原标签口径单独存放不混排。

## ③ 归档完整性 + Gitee 同步

- **SHA256_MANIFEST 全量重建**：3314+ 件（路径+大小+SHA256+存放位置）；大权重 200 个 **97.51GB 本地完整留存，仅入清单不入 Gitee**（原仓库 gitignore）。
- 归档 manifest（roll_archive）340+ 条 run 级记录与文件级清单互为印证；t28/t29/t30 证据件随交付入库。
- **Gitee**：tsfm-acpe / experiment-minimal-verify / `scripts/three_state_c0/ablation_main_20261217/`；
  本轮入库文本件 2404（结果/配置/日志/脚本 code/_server_code/logs_doc 实验日志全量/T24 包/T10-T11 统计件/归档证据）；
  排除 _archive_cleanup_20261217、patch_*.py、roll_archive.py（captain 管控）。
  **提交 `4b61f90`（ee97fb7..4b61f90），ls-remote 远端验证 = `4b61f90f6dbc7082eaeb7ab02ff810032632943d`**。
- roll_archive manifest **355 条 run 级记录全 complete**；文件级 SHA256_MANIFEST 3316 件（大权重 200 个 97.51GB 仅本地+清单）。

## ④ 待 Codex 项（codex_pending_markers.md，仅标注不放行）

T19 隔离（reproduce_allclose=False + rules 未独立标定，待复核方案）；T20 留负荷 pending_review（独立产物不存在）；
DS08c/T19 多种子未放行（round6 scoped release forbid 项）；no-film 同类发散禁扩种。

## ⑤ 收尾提示

**全部 GPU 实验已结束（服务器 p0_ncm 进程 0）**。请用户在 AutoDL 控制台执行关机（captain 不执行 shutdown）；
关机前确认：本地归档全量 SHA 核验通过、Gitee 文本已推送验证。
**备份语义更正（Codex 17:38）**：本地归档=全量（含 npz/pt 大文件）；**Gitee=仅文本件+SHA256 清单，不得表述为"仓库完整双备份"**。
先前"服务器无未归档唯一副本"表述过述——T17 补评扩展 10 份 s123/s456 leaveout.npz 曾为服务器唯一副本，现已按差集补齐本地（见§⑥）。

## ⑥ T17 补评扩展差集补齐（Codex 17:38 紧急指令，17:4x 执行，耗时 7.3s）

- 服务器 supplement_eval 最终 48 件；本地原仅 s42 集（5 npz+5 supp+7 logs）。**差集补齐 31 件**：
  10×s123/s456 leaveout.npz + 10×supp.json + 10×leave{u}_s123/s456.log + schedule_ext.log。
- **48/48 双端 SHA256+大小核验通过**；**15/15 npz 可加载验收通过**（allow_pickle，units/wt/y/yl/scores_max/channel_residual 键齐全，
  n=14144/17134/15796/12691/14774 与 expected 一致，grid_match 全 True）。
- **15 唯一 tag×3 种子留出机指标（leaveout_eval）**：

| tag | composite5 | auc_late | auc_full |
|---|---|---|---|
| leave2_s42 / s123 / s456 | 0.880320 / 0.908677 / 0.862831 | 0.973568 / 0.984242 / 0.949221 | 0.810813 / 0.813098 / 0.745166 |
| leave5_s42 / s123 / s456 | 0.940345 / 0.922921 / 0.934673 | 0.994101 / 0.989161 / 0.992804 | 0.886702 / 0.866930 / 0.880755 |
| leave10_s42 / s123 / s456 | 0.936601 / 0.927524 / 0.934645 | 0.990186 / 0.987736 / 0.989768 | 0.917821 / 0.882839 / 0.914625 |
| leave16_s42 / s123 / s456 | 0.924615 / 0.907219 / 0.938070 | 0.989048 / 0.986315 / 0.991989 | 0.920776 / 0.901209 / 0.929528 |
| leave18_s42 / s123 / s456 | 0.950217 / 0.948404 / 0.949834 | 0.995091 / 0.993345 / 0.994650 | 0.961717 / 0.942330 / 0.955818 |

  三种子均值±std(ddof1)：leave2 0.883943±0.023137 / leave5 0.932646±0.008887 / leave10 0.932923±0.004777 /
  leave16 0.923302±0.015468 / leave18 0.949485±0.000956。
- SHA256_MANIFEST 更新：3349 件（+10 npz 仅本地清单 +21 文本入 Gitee +2 证据件）；Gitee 文本 2427 件。
- 证据：`t17_supplement_ext_evidence.json`（逐件 SHA+npz 验收+15tag 指标）。不关机不删文件不新增计算。