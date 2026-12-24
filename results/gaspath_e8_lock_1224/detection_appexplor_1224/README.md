# detection_appexplor_1224 — 路径A固定协议检测补充分析（应用探索）

t6 交付目录。CPU 重算，不调参/不重训/不启动独立子集。定位=应用探索（非主要贡献）。
检测章节定位（captain 修正）：正面结果（晚段/已建立退化 AUC .91–.98 四数据集全面优于原方案 +0.056~+0.121）+ 诚实局限（早期及时检测未过预注册门控：DS02 clean10=0/4、DS04 机龄混淆）。主贡献=健康基准建模+动态响应校正。

| 文件 | 内容 |
|---|---|
| 固定协议声明与应用探索定位.md | 主报告：固定协议声明、DS02/DS04 逐机组检测、time-only 负对照、机龄混淆、门控失败与停止决定、论文表述约束 |
| detection_recompute.py | 重算脚本（measures.score 原样；both 32 行与 final_unit.csv 核对一致） |
| detection_recompute_console.log | 运行记录 |
| detection_units.csv | 逐种子×机组（both 42/123/789/ensemble + timeonly），全 measures 列 + clean10/clean20 |
| detection_units_summary.csv | 机组汇总（both 三种子等权 / both ensemble / timeonly） |
| negative_control.csv | 模型 vs 累计时间判别力逐机组 + 族均值（unit=-1） |
| age_confounding_check.csv | age_control 早期扣时间项相关中位数复核（DS04 联合 −.177 / 外接 −.290） |
| drift_time_control_check.csv | drift hours/cycle 对照复核（DS04 hours 4/4 clean，探索性航班级协议） |
| gate_evaluation.json | 预注册门控判定：gate_passed=false → 停止早期检测优化，降为案例分析+局限性 |
| late_auc_recompute.py | 晚段/全段/早期 AUC 独立重算（ensemble pooled 口径，核实 captain 24 数值一致） |
| late_auc_recompute_console.log | 运行记录 |
| late_full_early_auc.csv | joint both vs E8 原方案 full/early/late AUC（4 数据集，含 captain 公布值与 match_4dp 核验列） |
| late_auc_advantage.csv | joint − E8 优势（晚段 +0.056~+0.121 全面领先；全段领先；早期 DS04 近随机） |

上游：joint_1224（t1 验证）、age_1224（E3–E7）、e2_decision_1224（t3 路径A裁定/HOLD）。
Gitee 交付由 t4/integrator 统一纳入。