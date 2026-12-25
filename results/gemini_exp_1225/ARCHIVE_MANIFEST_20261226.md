# ARCHIVE_MANIFEST — Gemini方案改造_20261225 最终归档（t12）

- 构建时间：2026-12-26T06:11:42（服务器本地）
- 构建者：integrator（t12, attempt 44f5be3a）
- 源：connect.nmb1.seetacloud.com:33261:/root/autodl-tmp/gemini_exp_1225
- 归档树：_archive_t12/results（本目录）

## 交付范围
1. E0–E8 九阶段六件套（progress.log/failed_tasks.csv/metrics.csv/unit_metrics.csv/config_snapshot.json/SHA256SUMS.txt）。
2. 双口径 P1（冻结128s/10-90）+ P2（论文60s/50-50）汇总表与 paper_tables/*.tex 三线表（booktabs，西工大硕士论文格式）。
3. E8统一统计导出：summary_methods.csv / age_negative_controls.csv / tra_range_fp_audit.csv / stats_paired_holm.csv / all_units_merged.csv。
4. gate1/gate2/3 独立审计证据、Stage0预检/门控报告、全套日志与markers、代码快照、窗口标签provenance。
5. 大二进制仅MANIFEST：归档内 .npy/.pt → MANIFEST_large_files.csv；服务器 models/prepared/cache → MANIFEST_models/prepared/cache.csv。

## 完整性
- 构建前复核 runner 原始 SHA256SUMS：e0 451 / e1 298 / e2 272 / e3 408 / e4 200 / e5 4997 / e6 2 / final_summary 5 全过；e7 96/99 逐跑全过，3条汇总CSV为 t11 少样本补全批次的合法跑后更新（09脚本每批覆盖合并输出，现存仅f50批），偏差留痕 gates/archive_manifest_deviations.json；e7 六件套 metrics/unit_metrics 从全部144逐跑 unit.csv 以官方 aggregate_seed_then_unit 重建并与runner现存f50汇总精确对账。120少样本跑（480文件）为t11新增，再生清单全覆盖。
- 各阶段再生 SHA256SUMS 覆盖归档内全部文件；顶层 SHA256SUMS.txt 覆盖全树。
- 双端（服务器↔本地）逐文件SHA256比对：local_vs_remote_hash_report.json（传输校验后生成）。

## 同步策略
- 本地 D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\Gemini方案改造_20261225\results\：全量（含残差npy与头权重pt，~6.9G）——服务器实例关机删除前留存完整证据。
- Gitee wei-xiaowei_1/tsfm-acpe 分支 experiment-minimal-verify → results/gemini_exp_1225/：lite（全部文本证据+MANIFEST；不含npy/pt本体）。
- TSFM预训练大权重（3.1G）与 prepared（8.6G）/cache（1.8G）为可再生资产：仅MANIFEST，不传输。

## E0–E8 完成状态（详见README诚实结论摘要）
| 任务 | 状态 | 门控 |
|---|---|---|
| t1 Stage0 | COMPLETE | 预检+prep门控PASS（14/14 READY，DS04逐位exact） |
| t2 E0 | COMPLETE | ALL_PASS（D消融温和/强断言证伪如实） |
| t3 E1 | COMPLETE | 84跑0发散；A5止损→E2（预注册合法分支） |
| t4 E2 | COMPLETE | 72跑0发散；B5部分达成（gate1裁定） |
| t5 E4 | COMPLETE | 48跑0发散；TRA误报4/4降 |
| t6 gate1 | COMPLETE | 独立复算348跑≤3.1e-16；有条件放行5项 |
| t7 E5 | COMPLETE | 1056跑0失败；护城河骨干特异 |
| t8 E6 | COMPLETE | 90评估跑；ICL检索特异性正结果 |
| t9 E3 | COMPLETE | 135跑0失败；DAG定位最佳 |
| t10 E7 | COMPLETE | 24跑0发散；精度/提速门控未达如实 |
| t14 gate2/3 | COMPLETE | E5b/E6/E7独立审计裁定 |
| t11 E8 | COMPLETE | 全14子集5种子；冠军并列+Holm；诚信门控全过 |
| t12 归档 | 本提交 | 双端SHA256+Gitee同步 |
