# 论文表图对应表（t11 交付准备，只读核对供 Codex）

> 基准 TeX：`2-论文过程/Yet-Another-LaTeX-Template-for-NPU-Thesis/yanputhesis-sample.tex`（只读，未写回）。
> 权威口径：P0-A 核定标签（v2）重评分（DS02_标签与基线复核_20261218/windows.csv + audit.py 方法，本目录独立复算 diff=0）。
> 核对 187 项：一致 176；不一致 1；待Codex澄清/指针 4。
> 原标签历史结果（t10，0.9221 等）不得与核定口径（0.9231 等）混排（P0A 报告§5）。

| 条目 | TeX行号 | TeX值(只读转录) | 复算源值 | 源文件 | 状态 |
|---|---|---|---|---|---|
| tab:main-ablation full 均值 | 1826-1834 | 0.9231 | 0.923127 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation full std | 1826-1834 | 0.0093 | 0.00927385 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation no 均值 | 1826-1834 | 0.8781 | 0.87811 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation no std | 1826-1834 | 0.0062 | 0.00621638 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation no 配对数 | 1826-1834 | 4 | 4 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation no 配对差 | 1826-1834 | 0.0463 | 0.0462629 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation no p_Holm | 1826-1834 | 0.0168 | 0.0168389 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation scale 均值 | 1826-1834 | 0.9109 | 0.910859 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation scale std | 1826-1834 | 0.0118 | 0.0117591 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation scale 配对数 | 1826-1834 | 5 | 5 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation scale 配对差 | 1826-1834 | 0.0123 | 0.0122675 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation scale p_Holm | 1826-1834 | 0.2158 | 0.215824 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation shift 均值 | 1826-1834 | 0.9172 | 0.917228 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation shift std | 1826-1834 | 0.0073 | 0.00728404 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation shift 配对数 | 1826-1834 | 4 | 4 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation shift 配对差 | 1826-1834 | 0.0047 | 0.00467769 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation shift p_Holm | 1826-1834 | 0.3424 | 0.342358 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation det 均值 | 1826-1834 | 0.9063 | 0.906315 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation det std | 1826-1834 | 0.0155 | 0.0154938 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation det 配对数 | 1826-1834 | 5 | 5 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation det 配对差 | 1826-1834 | 0.0168 | 0.0168112 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation det p_Holm | 1826-1834 | 0.1608 | 0.160828 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation sampnokl 均值 | 1826-1834 | 0.9225 | 0.922457 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation sampnokl std | 1826-1834 | 0.0207 | 0.0207352 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation sampnokl 配对数 | 1826-1834 | 5 | 5 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation sampnokl 配对差 | 1826-1834 | 0.0007 | 0.000669445 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation sampnokl p_Holm | 1826-1834 | 0.9148 | 0.91478 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation concat 均值 | 1826-1834 | 0.9114 | 0.911419 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation concat std | 1826-1834 | 0.0114 | 0.0114146 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation concat 配对数 | 1826-1834 | 5 | 5 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation concat 配对差 | 1826-1834 | 0.0117 | 0.0117078 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation concat p_Holm | 1826-1834 | 0.2473 | 0.247338 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation resid 均值 | 1826-1834 | 0.919 | 0.918963 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation resid std | 1826-1834 | 0.0053 | 0.00525582 | corrected/corrected_arms.json | 一致 |
| tab:main-ablation resid 配对数 | 1826-1834 | 5 | 5 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation resid 配对差 | 1826-1834 | 0.0042 | 0.00416336 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation resid p_Holm | 1826-1834 | 0.4859 | 0.485926 | corrected/corrected_paired.json | 一致 |
| tab:main-ablation 表征层调制 | 1833 | 未收敛(n=0) | repr 5/5发散 FAILED在案 | G4_mod_position/per_seed/*.FAILED.json | 一致(描述性) |
| 正文L1842 no vs full 符号p | 1842 | 0.125 | 0.125 | corrected/corrected_paired.json | 一致 |
| 正文L1852 保守Holm concat | 1852 | 0.371 | 0.371008 | corrected/corrected_paired.json(F4 p_raw推) | 一致 |
| 正文L1852 保守Holm resid | 1852 | 0.9719 | 0.971853 | corrected/corrected_paired.json(F4 p_raw推) | 一致 |
| 正文L1848 全局+ID 晚段AUC均值 | 1848 | 0.9836 | 0.983609 | corrected/corrected_arms.json | 一致 |
| 正文L1848 全局+ID 晚段AUC std | 1848 | 0.0036 | 0.00358706 | corrected/corrected_arms.json | 一致 |
| 正文L1848 逐窗+ID 晚段AUC均值 | 1848 | 0.5176 | 0.517595 | corrected/corrected_arms.json | 一致 |
| 正文L1848 逐窗+ID 晚段AUC std | 1848 | 0.0016 | 0.00157831 | corrected/corrected_arms.json | 一致 |
| 正文L1850 IN composite5 | 1850 | 0.7831 | 0.78308 | p1b/p1b_recomputed.json | 一致 |
| 正文L1850 ID composite5 | 1850 | 0.9176 | 0.917595 | p1b/p1b_recomputed.json | 一致 |
| 正文L1850 IN 晚段AUC | 1850 | 0.8846 | 0.884595 | p1b/p1b_recomputed.json | 一致 |
| 正文L1850 ID 晚段AUC | 1850 | 0.9805 | 0.980499 | p1b/p1b_recomputed.json | 一致 |
| 正文L1850 符号p | 1850 | 0.0625 | 0.0625 | p1b/p1b_recomputed.json | 一致 |
| 正文L1850 IN 健康窗FPR% | 1850 | 6.26 | 6.26354 | P1B per_seed p1a_eval.confusion | 一致 |
| 正文L1850 ID 健康窗FPR% | 1850 | 7.54 | 7.53618 | P1A per_seed p1a_eval.confusion | 一致 |
| tab:ds02traditional 中位数偏差 全段AUC | 1727-1731 | 0.4873 | 0.487325 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 中位数偏差 早段AUC | 1727-1731 | 0.4841 | 0.484051 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 中位数偏差 晚段AUC | 1727-1731 | 0.4993 | 0.499295 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 中位数偏差 召回 | 1727-1731 | 0.0437 | 0.0437288 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 中位数偏差 误报 | 1727-1731 | 0.0424 | 0.0423575 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 中位数偏差 综合 | 1727-1731 | 0.5837 | 0.583716 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 主成分重构 全段AUC | 1727-1731 | 0.6387 | 0.638724 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 主成分重构 早段AUC | 1727-1731 | 0.4973 | 0.497303 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 主成分重构 晚段AUC | 1727-1731 | 0.7795 | 0.779493 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 主成分重构 召回 | 1727-1731 | 0.1449 | 0.144903 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 主成分重构 误报 | 1727-1731 | 0.0658 | 0.0658361 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 主成分重构 综合 | 1727-1731 | 0.7134 | 0.713413 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 工况线性回归 全段AUC | 1727-1731 | 0.67 | 0.67003 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 工况线性回归 早段AUC | 1727-1731 | 0.5156 | 0.515597 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 工况线性回归 晚段AUC | 1727-1731 | 0.827 | 0.826996 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 工况线性回归 召回 | 1727-1731 | 0.0284 | 0.0283786 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 工况线性回归 误报 | 1727-1731 | 0.0092 | 0.00919981 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 工况线性回归 综合 | 1727-1731 | 0.7094 | 0.709433 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 近邻距离 全段AUC | 1727-1731 | 0.5582 | 0.558247 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 近邻距离 早段AUC | 1727-1731 | 0.4851 | 0.485103 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 近邻距离 晚段AUC | 1727-1731 | 0.6405 | 0.640478 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 近邻距离 召回 | 1727-1731 | 0.1569 | 0.156942 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 近邻距离 误报 | 1727-1731 | 0.1453 | 0.14528 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 近邻距离 综合 | 1727-1731 | 0.6341 | 0.634131 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 局部离群因子 全段AUC | 1727-1731 | 0.5439 | 0.543887 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 局部离群因子 早段AUC | 1727-1731 | 0.4941 | 0.494096 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 局部离群因子 晚段AUC | 1727-1731 | 0.5993 | 0.599259 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 局部离群因子 召回 | 1727-1731 | 0.0589 | 0.058907 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 局部离群因子 误报 | 1727-1731 | 0.0742 | 0.0741735 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional 局部离群因子 综合 | 1727-1731 | 0.594 | 0.593992 | DS02复核包/all_metrics.csv(unit=all) | 一致 |
| tab:ds02traditional Chronos-FRD 全段AUC | 1732 | 0.8983 | 0.898268 | corrected/corrected_arms.json | 一致 |
| tab:ds02traditional Chronos-FRD 早段AUC | 1732 | 0.8115 | 0.811511 | corrected/corrected_arms.json | 一致 |
| tab:ds02traditional Chronos-FRD 晚段AUC | 1732 | 0.9836 | 0.983609 | corrected/corrected_arms.json | 一致 |
| tab:ds02traditional Chronos-FRD 召回 | 1732 | 0.7686 | 0.768577 | corrected/corrected_arms.json | 一致 |
| tab:ds02traditional Chronos-FRD 误报 | 1732 | 0.0995 | 0.0995113 | corrected/corrected_arms.json | 一致 |
| tab:ds02traditional Chronos-FRD 综合 | 1732 | 0.9231 | 0.923127 | corrected/corrected_arms.json | 一致 |
| 正文L1737 OLS检出窗数TP | 1737 | 660 | 660 | DS02复核包/all_metrics.csv | 一致 |
| 正文L1737 OLS误报窗数FP | 1737 | 96 | 96 | DS02复核包/all_metrics.csv | 一致 |
| tab:healthy-scale-paired full n | 1751-1753 | 5 | 5 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired full 均值 | 1751-1753 | 0.9176 | 0.917595 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired full std | 1751-1753 | 0.0207 | 0.0207057 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired full 全段AUC | 1751-1753 | 0.8966 | 0.896636 | P1A per_seed p1a_eval | 一致 |
| tab:healthy-scale-paired full 早段AUC | 1751-1753 | 0.8111 | 0.811087 | P1A per_seed p1a_eval | 一致 |
| tab:healthy-scale-paired full 健康FPR% | 1751-1753 | 7.54 | 7.53618 | P1A per_seed p1a_eval.confusion | 一致 |
| tab:healthy-scale-paired no n | 1751-1753 | 4 | 4 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired no 均值 | 1751-1753 | 0.8798 | 0.87982 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired no std | 1751-1753 | 0.0046 | 0.00455368 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired no 全段AUC | 1751-1753 | 0.8508 | 0.850833 | P1A per_seed p1a_eval | 一致 |
| tab:healthy-scale-paired no 早段AUC | 1751-1753 | 0.7394 | 0.7394 | P1A per_seed p1a_eval | 一致 |
| tab:healthy-scale-paired no 健康FPR% | 1751-1753 | 7.39 | 7.3862 | P1A per_seed p1a_eval.confusion | 一致 |
| tab:healthy-scale-paired cnnae n | 1751-1753 | 5 | 5 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired cnnae 均值 | 1751-1753 | 0.8954 | 0.895434 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired cnnae std | 1751-1753 | 0.0189 | 0.0189313 | p1a/p1a_recomputed.json | 一致 |
| tab:healthy-scale-paired cnnae 全段AUC | 1751-1753 | 0.8512 | 0.851243 | P1A per_seed p1a_eval | 一致 |
| tab:healthy-scale-paired cnnae 早段AUC | 1751-1753 | 0.7238 | 0.723788 | P1A per_seed p1a_eval | 一致 |
| tab:healthy-scale-paired cnnae 健康FPR% | 1751-1753 | 10.81 | 10.8117 | P1A per_seed p1a_eval.confusion | 一致 |
| 正文L1758 full-no Δ | 1758 | 0.0342 | 0.0341508 | p1a/p1a_recomputed.json | 一致 |
| 正文L1758 full-cnnae Δ | 1758 | 0.0222 | 0.022161 | p1a/p1a_recomputed.json | 一致 |
| 正文L1758 full-no p_Holm | 1758 | 0.0841 | 0.084063 | p1a/p1a_recomputed.json | 一致 |
| 正文L1758 full-cnnae p_Holm | 1758 | 0.375 | 0.194406 | p1a/p1a_recomputed.json | **不一致** |
| 正文L1758 full-cnnae p_Holm 说明 | 1758 | TeX=0.3750 | 复算Holm=0.1944；0.3750=符号检验p(0.3750) | p1a/p1a_recomputed.json | **待Codex澄清**：正文称Holm校正p，但数值等于符号检验p；P1A-F预注册Holm2=0.0841/0.1944 |
| 正文L1760 PCA(strict) composite5 | 1760 | 0.8579 | 0.857945 | p1a/p1a_recomputed.json | 一致 |
| tab:detection-latency k=1 u11 | 2265-2267 | -58.37 | -58.3667 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=1 u14 | 2265-2267 | -20.05 | -20.05 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=1 u15 | 2265-2267 | -40.57 | -40.5667 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=1 u20 | 2265-2267 | -53.55 | -53.55 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=3 u11 | 2265-2267 | -57.52 | -57.5167 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=3 u14 | 2265-2267 | -18.95 | -18.95 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=3 u15 | 2265-2267 | -36.88 | -36.8833 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=3 u20 | 2265-2267 | -49.43 | -49.4333 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=5 u11 | 2265-2267 | -41.63 | -41.6333 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=5 u14 | 2265-2267 | -18.4 | -18.4 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=5 u15 | 2265-2267 | -36.85 | -36.85 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:detection-latency k=5 u20 | 2265-2267 | -47.93 | -47.9333 | DS02复核包/events.csv(global,s42) | 一致 |
| tab:selfcal-latency u11 健康越限率% | 2297-2300 | 1.27 | 1.26582 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u11 首次告警 | 2297-2300 | 6.38 | 6.38333 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u11 退化后延迟 | 2297-2300 | 6.38 | 6.38333 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u14 健康越限率% | 2297-2300 | 0.56 | 0.55918 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u15 健康越限率% | 2297-2300 | 2.0 | 2.00382 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u15 首次告警 | 2297-2300 | 8.4 | 8.4 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u15 退化后延迟 | 2297-2300 | 8.4 | 8.4 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u20 健康越限率% | 2297-2300 | 3.87 | 3.87447 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u20 首次告警 | 2297-2300 | -21.67 | -21.6667 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency u20 退化后延迟 | 2297-2300 | 11.68 | 11.6833 | DS02复核包/events.csv(5pct,k3,s42) | 一致 |
| tab:selfcal-latency 标定阈值列 | 2297-2300 | 0.02168/0.79205/0.01201/0.00476 | events.csv无阈值列 | DS02复核包/supplement.py或diagnostics.py（生成脚本） | 仅指针(待Codex核对) |
| tab:ds02event u11 健康窗数 | 2348-2351 | 3254 | 3254 | DS02复核包/events.csv(common,k3) | 一致 |
| tab:ds02event u11 全局事件率 | 2348-2351 | 45.73 | 45.7283 | DS02复核包/events.csv(common,k3,5seeds) | 一致 |
| tab:ds02event u11 机组事件率 | 2348-2351 | 0.0 | 0 | DS02复核包/events.csv(fixed,k3,5seeds) | 一致 |
| tab:ds02event u11 机组检出 | 2348-2351 | 5/5 | 5/5 | DS02复核包/events.csv(fixed,k3) | 一致 |
| tab:ds02event u11 延迟中位数 | 2348-2351 | 87.32 | 87.3167 | DS02复核包/events.csv(fixed,k3,post) | 一致 |
| tab:ds02event u14 健康窗数 | 2348-2351 | 903 | 903 | DS02复核包/events.csv(common,k3) | 一致 |
| tab:ds02event u14 全局事件率 | 2348-2351 | 124.92 | 124.917 | DS02复核包/events.csv(common,k3,5seeds) | 一致 |
| tab:ds02event u14 机组事件率 | 2348-2351 | 0.0 | 0 | DS02复核包/events.csv(fixed,k3,5seeds) | 一致 |
| tab:ds02event u14 机组检出 | 2348-2351 | 0/5 | 0/5 | DS02复核包/events.csv(fixed,k3) | 一致 |
| tab:ds02event u15 健康窗数 | 2348-2351 | 2157 | 2157 | DS02复核包/events.csv(common,k3) | 一致 |
| tab:ds02event u15 全局事件率 | 2348-2351 | 42.28 | 42.2809 | DS02复核包/events.csv(common,k3,5seeds) | 一致 |
| tab:ds02event u15 机组事件率 | 2348-2351 | 0.0 | 0 | DS02复核包/events.csv(fixed,k3,5seeds) | 一致 |
| tab:ds02event u15 机组检出 | 2348-2351 | 5/5 | 5/5 | DS02复核包/events.csv(fixed,k3) | 一致 |
| tab:ds02event u15 延迟中位数 | 2348-2351 | 8.4 | 8.4 | DS02复核包/events.csv(fixed,k3,post) | 一致 |
| tab:ds02event u20 健康窗数 | 2348-2351 | 2921 | 2921 | DS02复核包/events.csv(common,k3) | 一致 |
| tab:ds02event u20 全局事件率 | 2348-2351 | 38.62 | 38.6169 | DS02复核包/events.csv(common,k3,5seeds) | 一致 |
| tab:ds02event u20 机组事件率 | 2348-2351 | 1.64 | 1.64327 | DS02复核包/events.csv(fixed,k3,5seeds) | 一致 |
| tab:ds02event u20 机组检出 | 2348-2351 | 5/5 | 5/5 | DS02复核包/events.csv(fixed,k3) | 一致 |
| tab:ds02event u20 延迟中位数 | 2348-2351 | 11.68 | 11.6833 | DS02复核包/events.csv(fixed,k3,post) | 一致 |
| tab:app-dual s42 late综合 | 3006-3010 | 0.928 | 0.928011 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s42 full综合 | 3006-3010 | 0.913 | 0.912975 | corrected/corrected_per_seed.csv(复算) | 一致 |
| tab:app-dual s42 AUC_late | 3006-3010 | 0.9868 | 0.986805 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s123 late综合 | 3006-3010 | 0.9097 | 0.909651 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s123 full综合 | 3006-3010 | 0.8884 | 0.888391 | corrected/corrected_per_seed.csv(复算) | 一致 |
| tab:app-dual s123 AUC_late | 3006-3010 | 0.9785 | 0.97846 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s456 late综合 | 3006-3010 | 0.9181 | 0.918142 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s456 full综合 | 3006-3010 | 0.8997 | 0.899666 | corrected/corrected_per_seed.csv(复算) | 一致 |
| tab:app-dual s456 AUC_late | 3006-3010 | 0.9813 | 0.981303 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s789 late综合 | 3006-3010 | 0.9332 | 0.9332 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s789 full综合 | 3006-3010 | 0.9174 | 0.9174 | corrected/corrected_per_seed.csv(复算) | 一致 |
| tab:app-dual s789 AUC_late | 3006-3010 | 0.9853 | 0.985314 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s2024 late综合 | 3006-3010 | 0.9266 | 0.926629 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual s2024 full综合 | 3006-3010 | 0.9119 | 0.911861 | corrected/corrected_per_seed.csv(复算) | 一致 |
| tab:app-dual s2024 AUC_late | 3006-3010 | 0.9862 | 0.986162 | corrected/corrected_per_seed.csv | 一致 |
| tab:app-dual 均值late | 3012 | 0.9231 | 0.923127 | corrected/corrected_arms.json | 一致 |
| tab:app-dual 均值full | 3012 | 0.9061 | 0.906058 | corrected/corrected_per_seed.csv(复算) | 一致 |
| tab:app-dual 均值AUC_late | 3012 | 0.9836 | 0.983609 | corrected/corrected_arms.json | 一致 |
| 正文L1776 full 全段det@1%FPR | 1776 | 23.84 | 23.8391 | DS02复核包/roc.csv(4共同种子) | 一致 |
| 正文L1776 full 早段det@1%FPR | 1776 | 0.94 | 0.935243 | DS02复核包/roc.csv(4共同种子) | 一致 |
| 正文L1776 full 早段det@5%FPR | 1776 | 33.79 | 33.7934 | DS02复核包/roc.csv(4共同种子) | 一致 |
| 正文L1776 no 早段det@5%FPR | 1776 | 4.46 | 4.45906 | DS02复核包/roc.csv(4共同种子) | 一致 |
| 正文L1776 full 早段det@10%FPR | 1776 | 59.97 | 59.9738 | DS02复核包/roc.csv(4共同种子) | 一致 |
| 正文L1776 no 早段det@10%FPR | 1776 | 21.76 | 21.7578 | DS02复核包/roc.csv(4共同种子) | 一致 |
| fig:lowfpr | 1767-1772 | figures/audit-roc.pdf | roc.csv + scores.npz | DS02复核包/roc.csv；图由Codex生成 | 仅指针(数据已核对) |
| fig:sensor-onset | 2278-2283 | figures/fig-sensor-onset.pdf | u20逐通道误差（复核包diagnostics.py） | DS02复核包/diagnostics.py | 仅指针(待Codex核对) |
| fig:n01-evidence | 2307-2312 | figures/review-alarm.pdf | events.csv(5pct/global,k3,s42)+scores.npz | DS02复核包/events.csv | 仅指针(数据已核对) |
| fig:detection-timeline | 2318-2323 | figures/review-stages.pdf | scores.npz+windows.csv(阶段越限率) | DS02复核包/scores.npz | 仅指针(待Codex核对) |
| G1支路贡献图(t10) | 未入TeX | — | g1_branch_contribution.png/.pdf | G1_film_branch/figures/（原标签历史口径） | 仅指针：核定口径图如需由Codex定夺；原标签图不得与核定表混排 |
| P1-C事件级/预算结果 | 未入TeX | — | p1c_recomputed.json + machine_readable/ | P1C_事件级评价与在线稳定性_20261219/ | 仅指针：k3确认/预算≤1次100h，全局P99下无臂达标（full 39.1/no 31.4/cnnae 67.9），供Codex写入 |
| tab:film-gain/fig:film-gain(DS04/07) | 1920-1961 | 核定标签增益 | P0C核查包 | P0C_外部数据与历史消融核查_20261218/ | 仅指针：不在本批清单（t14域） |

## 需 Codex 处理的事项

1. **正文L1758**：full-cnnae 的“Holm校正p=0.3750”与预注册 P1A-F Holm2 复算值 0.1944 不符；0.3750 恰为符号检验 p。请澄清口径（改数值或改表述）。
2. tab:selfcal-latency 标定阈值列、fig:sensor-onset、fig:detection-timeline 的生成脚本输出请 Codex 自行复核（本表仅指针）。
3. P1-C 事件级/误报预算结果与 G1 支路贡献图尚未入 TeX；是否写入及口径（核定标签）由 Codex 决定，机器可读件已备。
4. 本批未含 G5/G6/T16 及 T17-T22（未完成或不在清单）；T16 完成后需补核定口径统计再入表。

## 源文件索引

- 核定重算：`T11_delivery_prep/corrected/`（corrected_arms.json / corrected_paired.json / corrected_per_seed.csv）
- P1-A/B/C：`T11_delivery_prep/p1a|p1b|p1c/`；机器可读：`T11_delivery_prep/machine_readable/`
- 复核包：`04_实验结果汇总/DS02_标签与基线复核_20261218/`（windows.csv/rescored.csv/paired.csv/all_metrics.csv/events.csv/roc.csv）
- 原标签历史：`T10_stats_recompute/` 与 `T11_delivery_prep/original_label/`