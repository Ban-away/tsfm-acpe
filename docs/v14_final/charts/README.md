# 实验图表说明（v14.7终稿）

## 当前有效图表（v14.7终值）
- `fig5_2_baselines_v3_n5.png`：A1基线公平对照（**主线0.9221±0.0083 vs CNN-AE公平0.8420±0.0529，n=5 vs n=5，独立双样本p=0.017显著；Holm校正p=0.034仍显著**；附逐种子散点与旧协议参考柱）
- `fig5_5_cross_dataset_v3_n5.png`：跨数据集验证（干净协议；**CODLAG柱已删除**——AUC 0.512伪影；FD001-4=4种子、HAI=2种子、DS02=5种子；Zenodo T3退化不列图）
- `fig5_7_cmapss_subsets_v3_n4.png`：C-MAPSS FD001-004（干净协议，**4种子**：0.890/0.754/0.739/0.660，附逐种子散点与AUC标注）
- `fig_e3_four_arm_v5_n5.png`：E3四臂**v14.7（四臂全部n=5）**——D 0.9221±0.0083/B 0.9107±0.0025/A 0.8776±0.0047/**C 0.6581±0.0045（n=5）**；DvsA p=0.001、DvsB p=0.094(4/5)、A1 p=0.017(Holm 0.034)；附VUS-PR佐证（D 0.942>B 0.930>A 0.903>C 0.882）
- `fig_deep_baselines_fair.png`：**C1深度基线同协议四架构层级**（LSTM-AE 0.440/LSTM-VAE 0.444/MLP-AE 0.513/CNN-AE 0.842/本文 0.922）
- `fig_fd004_attribution.png`：**B1 FD004归因分解**（逐发动机AUC直方图≈17%<随机 + 六工况均匀）
- `fig5_3_ablation_v2_fixed.png`：消融固定P99 vs 旧P80最优（排序不可靠的对照展示）
- `fig_e1_cleaning_redo.png`：E1清洗重做（清洗效果模型特异性：CNN-AE显著有害-0.077/Chronos上quantile显著有害-0.019、sigma3不显著——幅度模型相关）
- `fig5_5b_protocol_audit_before_after.png`：协议审计前后对照
- `fig5_4_pretraining.png` / `fig5_6_detection_delay.png`（协议干净，仍有效）

## 保留但已过时（勿引用）
- `fig5_2_baselines_v2_fair.png`（三种子旧值0.9175/0.8314——已被v3替代）
- `fig5_5_cross_dataset_v2_clean.png`（含CODLAG柱+FD三种子旧值——已被v3替代）
- `fig5_7_cmapss_subsets_v2_clean.png`（三种子旧值——已被v3替代）
- `fig_e3_four_arm_v4_actual_pr.png`（v14.5版C臂n=3——**已被v5替代**）
- `fig_e3_four_arm_v3_n5.png`（v14.4 fallback版：D 0.9183、p=0.101/0.0001——已被v4替代）
- `fig_e3_four_arm_v2_fixed.png`（n=3版——已被替代）
- `fig5_2_baselines.png` / `fig5_3_ablation*.png` / `fig5_5_cross_dataset.png` / `fig5_7_*.png`（旧泄漏值）
- `fig5_7_hai_versions.png`（HAI旧值，干净版见补充日志）

## 数据来源（v14.7）
- 基线/A1：`5_2/mainline_result.json`（**顶层n=5**）+ `baseline_cnn_ae_fair_ncmapss.json`（老3种子）+ `baseline_cnn_ae_fair_s789/s2024.json`（新2种子，字段完整含npz复算）
- 深度基线四架构：`5_2/baseline_{mlp,lstm}_ae/lstm_vae fair_ncmapss.json`（各3种子）
- 传统基线：`5_2/traditional_baselines_clean_v2.json`（10数据集×5方法，协议对齐版）
- E3四臂：`E3/final_statistics_actual_pr.json`（**n=5权威统计**）+ `E3/e3_fixed_rule_scores.json`（四臂全部n=5）+ `E3/e3_{D_film,B_corrected,A_none,C_binmean}_seed{42,123,456,789,2024}.json`（20个明细，含真实PR/unified_score/VUS-PR）
- VUS-PR：`E3/vus_pr_results_v147.json`（20个run，D 0.942>B 0.930>A 0.903>C 0.882）
- FD004归因：`fd004_attr_v2/fd004_attribution_analysis.json`（4种子全部与归档逐位复现）
- 消融：`5_3/ablation_fixed_summary.json`；E1：`E1/e1_chronos_n3_final.json`（n=3）
- 跨数据集/FD/HAI/Zenodo：`5_7/clean_protocol_summary.json`（FD001-4 n=4、HAI n=2、Zenodo n=3、DS02取自E3 n=5）
- 固定FPR召回：`E3/fixed_fpr_recall.json`；延迟权衡：`5_2/delay_fpr_curve.json`
