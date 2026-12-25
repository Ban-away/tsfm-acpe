# Gemini方案改造_20261225 实验归档（E0–E8 全阶段）

> 构建：integrator（t12）· 2026-12-26T06:11:42 · 源服务器 connect.nmb1.seetacloud.com:33261:/root/autodl-tmp/gemini_exp_1225
> 论文：《时序大模型驱动的燃机气路性能退化检测技术研究》· 14子集（N-CMAPSS 9 + AGTF30 5变体）· 总窗数 2,336,039（stride=60 代码核实）

## 目录结构
- `E0_baselines/` … `E8_final/`：每阶段六件套 `progress.log / failed_tasks.csv / metrics.csv / unit_metrics.csv / config_snapshot.json / SHA256SUMS.txt` + 原始逐跑产物（残差 .res.npy、机组 .unit.csv、权重 .pt、配置/日志）。
- `stage0/`：预检报告 + 环境快照 + Stage0门控报告 + 日志（准备阶段，无metrics六件）。
- `gates/`：gate1（t6）与 gate2/3（t14）独立审计证据 + 各阶段编排失败台账 + 汇总JSON。
- `final_summary/`：E8统一统计 `summary_methods.csv / all_units_merged.csv / age_negative_controls.csv / tra_range_fp_audit.csv / stats_paired_holm.csv`。
- `paper_tables/`：西工大硕士论文三线表（booktabs）`tab_main_summary.tex / tab_stats_holm.tex / tab_age_controls.tex`，双口径 P1（冻结128s/10-90）+ P2（论文60s/50-50）。
- `code/`：套件代码快照（不含 __pycache__；含 .orig_backup 修复留痕）。
- `logs/`：全部 logs_* 与 markers_*（逐字归档）。`labels/`：预处理窗口标签provenance。`staging_scripts/`：runner辅助分析脚本。
- `MANIFEST_large_files.csv`：归档内全部 .npy/.pt（path,bytes,sha256）。**Gitee 仓库仅含本清单，不含二进制本体**；本地 results/ 含全量二进制。
- `MANIFEST_models.csv / MANIFEST_prepared.csv / MANIFEST_cache.csv`：服务器 TSFM 预训练权重（3.1G）/ prepared（8.6G）/ cache（1.8G）的 sha256 清单——可再生资产，不随归档传输，供重下载/重预处理后核验。
- `SHA256SUMS.txt`：顶层全树清单（除自身与 local_vs_remote_hash_report.json）。

## 六件套来源映射（忠实 copy/rename，无新造数值）
| 阶段 | metrics.csv | unit_metrics.csv | failed_tasks.csv | config_snapshot.json |
|---|---|---|---|---|
| E0 | e0_summary.csv | e0_units.csv | 原始failed_tasks.csv(0行) | 4分片run_config+env_snapshot嵌入 |
| E1/E2/E4 | e{1,2,4}_summary.csv | e{1,2,4}_units.csv | stage1_parallel_failed.csv按前缀过滤(0行) | stage1_config_env+stage1_summary嵌入 |
| E3 | e3_summary.csv | e3_units.csv | e3_parallel_failed.csv(0行) | e3_config嵌入 |
| E5 | e5_summary.csv | e5_units.csv | e5_parallel_failed.csv(0行) | e5_config_env等5JSON嵌入 |
| E6 | e6_summary.csv | e6_units.csv | 重建空台账(t8报告0失败,留痕) | e6_config嵌入 |
| E7 | t12重建：144逐跑unit.csv→官方aggregate_seed_then_unit（runner现存e7_summary.csv仅f50批，逐字保留并精确对账） | t12重建：144逐跑unit.csv拼接（runner现存e7_units.csv仅f50批，逐字保留） | 重建空台账(t10/t11报告144跑0失败,留痕) | e7_config嵌入+重建留痕 |
| E8 | final_summary/summary_methods.csv | final_summary/all_units_merged.csv | e8champ+e8orig合并(0行) | e8_prep_report+env_snapshot嵌入 |

各阶段 `SHA256SUMS_original.txt` 为 runner 原始清单（构建前逐条复核；e0-e6/final_summary 全过，e7 96/99 逐跑全过+3条汇总CSV为t11合法跑后更新，偏差留痕 `gates/archive_manifest_deviations.json`）；`SHA256SUMS.txt` 为归档再生清单（覆盖含六件套在内的全部文件）。
`progress.log` 为原始运行日志逐字拼接（头部列明来源清单）；`config_snapshot.json` 内嵌原始配置JSON原文并记录六件套来源SHA256。

## 诚信准则执行（三准则）
1. 严禁泄漏：X_v/T/hs/elapsed/RUL 禁输入（代码强制）；异方差头禁接收 y（梯度隔离断言过）；阈值仅健康验证标定（val→test漂移已如实披露）。
2. 严禁机龄伪装：time-only/flight-only/扣age偏Spearman/受控配对 5项负对照全套从残差重算（time_only_early_auc=1.0 如实披露为平凡可分基线）。
3. 严禁软靶子：交互回归/Lag-MLP/TCN/CNN-AE/E8-Orig字面+映射双口径/随机骨干/full-zero 全配；机组级配对+Holm（n=130独立机组）。

## 诚实结论摘要（阴性不粉饰）
- E0：D消融方向4/4正确但温和（均值比1.0205），"亚patch第一败因"强断言未复现；X_v泄漏演示早期AUC≈0.5（设计AUC=1.0未复现，审计脚本索引bug已修正）。
- E1：A5全开物理注意力未稳定胜full-zero（预注册止损触发→E2接管）；A4_plusDQKS为最优臂。
- E2：B5旗舰胜full_zero 2/4（DS02/DS04），AGTF30显著微逊~1.4%；B3超网络4/4胜B0纯LPV；全量预训练≈随机（增益留E5少样本检验）。
- E4：TRA大极差误报占比4/4降（DS04 −32.2pp最强）；"91%→23%"特定目标未达（基模型不同）；趋势by10升4/4（val标定预算内）。
- E5：护城河骨干特异——flowstate/tirex2冷启动显著优于随机（Holm<.01），chronos2预训练vs随机阴性；无cherry-pick。
- E6：icl_knn lateauc .899 > 随机对照 .884 > 零样本 .868（检索特异性成立）；clean10略权衡如实。
- E3：物理DAG定位Top1=.243最佳+fp100降；dynerr/lateauc非一致优（DAG价值在可解释定位）。
- E7：学生/教师dynerr比1.05-1.21（>1.03目标未达）；头对头提速~2×（head-only基准）；gate2/3已补全完整教师CPU基准 full_teacher_speedup≈195×（学生纯LPV-SSM无需119M编码器，gates/_gate23_audit/e7_bench.json）。注意：09脚本每批覆盖合并CSV，runner现存e7汇总仅f50批；六件套metrics/unit_metrics由t12从144逐跑unit.csv以官方聚合函数忠实重建（f50子集精确对账），E8统计表纳入student_*_f25为少样本代表口径（t11）。
- E8：lateauc A4/B5显著胜full_zero（+.0021/+.0037, Holm p<.002）；B5/full_zero显著≫E8-Orig字面/e8_ymap/CNN-AE/交互回归；dynerr B5胜full_zero（−.00009, p=.02）。冠军并列，AGTF30不宣称旗舰优。

## 校验
```bash
cd results && sha256sum -c SHA256SUMS.txt          # 全树（本地含二进制）
cd results/gemini_exp_1225 && sha256sum -c SHA256SUMS.txt   # Gitee lite（二进制见MANIFEST_large_files.csv）
```
local_vs_remote_hash_report.json 记录双端逐文件SHA256比对结果（传输后生成）。

## 再生
代码（code/）+ 原始h5数据 + 冻结协议（种子42/123/789；E8加2024/456）可再生全部产物；
预训练权重按 MANIFEST_models.csv 从HF重下载（t1已逐一核对LFS oid）；prepared 按 01_prepare ALL14 再生后对 MANIFEST_prepared.csv 核验。
