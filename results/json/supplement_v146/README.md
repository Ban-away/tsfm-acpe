# v14.6 终稿归档（2026-11-11）

## 内容
- `results/json/supplement_v146/e3/`：E3四臂18个逐种子明细JSON（每条all_scores条目含pr_auc+unified_score，真实PR-AUC）+ e3_fixed_rule_scores.json（n=5）+ e3_unified_scores.json（老9+新6条目）+ final_statistics_actual_pr.json（权威统计）+ new_seed_pr_auc.json
- `results/json/supplement_v146/mainline_5_2/`：mainline_result.json（顶层n=5重构+Holm校正）+ mainline_vs_cnnae_fair.json + CNN-AE公平版5种子（3+2独立JSON）
- `results/json/supplement_v146/clean_5_7/`：clean_protocol_summary.json（10数据集干净协议，FD n=4/HAI n=2/Zenodo n=3）
- `results/json/supplement_v146/npz_raw_scores/`：16个raw_scores npz（PR-AUC/AUC_full可独立复算）
- `docs/v14_final/`：完整实验设计.md（v14.6）+ 任务计划列表.md（v14.6）+ 4张终值图表

## 关键口径
- 统一综合得分 = (F1 + PR-AUC + AUC_late + Precision + (1-FPR)) / 5
- E3/主线统计：固定规则max+P99（各臂各种子统一），PR-AUC全部实际计算（无fallback）
- E3明细JSON内composite_5=(auc_late+auc_full+f1+acc+(1-fpr))/5、composite_8为8指标版——均为脚本内部合成指标，**不含PR-AUC**（18文件×24工作点逆向验证精确匹配）
- 主检验：DvsA t=8.651 p=0.001；DvsB t=2.184 p=0.094（d_z=1.09）；A1独立双样本 t=2.993 p=0.017；Holm(3族)校正后DvsA p=0.003、A1 p=0.034仍显著
- CODLAG已从证据删除（AUC 0.512伪影）

