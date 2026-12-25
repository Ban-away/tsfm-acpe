# t15 关机前全面核查报告（Gemini方案改造_20261225 · E0–E8）

> 执行：integrator（t15, attempt 4a3b404c）· 日期：2026-12-26 · 用户授权自主关机（前提：任务按要求全完成）
> 方法：服务器只读盘点 + **自实现公式独立复算**（不 import src.eval）+ 双端 SHA256 + 代码级泄漏审计 + 方案/遗漏逐项核对
> 服务器：connect.nmb1.seetacloud.com:33261 · 本地归档：Gemini方案改造_20261225/results/（6.67GB/10492文件）

## 总裁定：**六项核查全过（PASS）→ 已执行自主关机**

| 项 | 裁定 | 关键证据 |
|---|---|---|
| ① 实验完整性 | PASS | E8冠军350跑(5法×14集×5种子全)+E8-Orig140+E5 1248(zoo1056+E5b192)+11个failed_tasks全0行 |
| ② 结果诚信 | PASS | 独立复算max_rel_diff=0.0(20样本×6指标+5机龄)；SHA256双端全过；2225残差+280权重0发散；机龄98×5项；泄漏隔离代码强制 |
| ③ 方案5条件 | PASS | 冠军并列+Holm显著胜基线；E7阴性如实；E5b分离裁定；三句强断言已加注；P1/P2双口径LaTeX |
| ④ 遗漏排查 | PASS | E7少样本144跑已补；E3/E6残差+机龄对照gate23补齐；E5b预训练vs架构分离裁定齐 |
| ⑤ 问题修复 | PASS | 设计文档三句强断言加注（t15修复）；e7汇总CSV跑后更新偏差t12已留痕；无NaN/OOM/失败 |
| ⑥ 归档双端 | PASS | 本地10490/10490；Gitee lite字节级+fresh clone复核；MANIFEST齐全；LaTeX+W/T/L齐全 |
| ⑦ 自主关机 | 已执行 | SSH poweroff/shutdown已发；实例SSH/TCP端点不可达（TcpTestSucceeded=False）；建议控制台最终确认 |

---

## ① 实验完整性（PASS）

服务器逐跑盘点（从 *.unit.csv 提取 family/method/seed）：
- **E8冠军**：350跑 = 5方法（A4_plusDQKS / B5_flagship_BAD_chronos2 / full_zero_withD / cnn_ae / lagInteract_ridge）× **14子集** × **5种子[42,123,456,789,2024]**；每方法 full_14x5=True（70 job×5法）。
- **E8-Orig**：140跑 = 2口径（e8orig字面 / e8_ymap映射）× 14子集 × 5种子（70跑：31新微调+39存档复用，8100步原协议）。
- **E5**：1248跑 = zoo 1056（9骨干×8预算×3种子×4集=864 TSFM + lagMLP/pureSSM对照192）+ **E5b干净同架构对照192**（random_flowstate/random_tirex2，seed456，同arch/config/pca_dim）。104方法×4集×3种子。
- **E0**：144跑（14法×4集，神经臂3种子+确定性臂seed0）；**E1**：84（7臂）；**E2**：72（6臂）；**E4**：48（4变体）；**E3**：135（5臂×9族×3种子）；**E7**：144（6预算×2臂×4集×3种子，含少样本补全）；**E6**：90评估跑（3臂×10目标×3种子，648单位行）。
- **DS07**：E8冠军/E8-Orig/机龄对照均含DS07 ✓。
- **failed_tasks**：11个台账（stage1/prewarm/e5/e3/e8champ/e8orig/e0×5）**全0行**。
- prepared 14子集全。
- **口径说明（诚实）**：5种子×14子集为 **E8正式收官矩阵**；E0–E7消融按冻结Stage1–3协议（MVP4或9族，3种子[42,123,789]），属分阶段设计而非遗漏（gate1已批准）。

## ② 结果诚信核验（PASS，独立）

- **自实现公式独立复算**（t15_recompute.py，不导入套件评估函数）：20代表性样本（E8冠军A4/B5/full_zero/cnn_ae/lagInteract覆盖DS01/DS02/DS04/DS07/HPC/HPT/HPTLPT/LPCHPC/ALL×多种子 + E0/E1/E2/E4/E5/E7/E3各1–3跑），从 .res.npy + prepared meta 独立重算 **err/dynerr/earlyauc_p1/lateauc_p1/fp100/clean10** 及 **机龄负对照5项**，与runner unit.csv比对：**max_rel_diff = 0.0**（远优 rtol≤1e-6），20/20 OK。
- **SHA256**：服务器原始清单 e0 451/e1 298/e2 272/e3 408/e4 200/e5 4997/e6 2/final 5 **全过**；e7 96/99逐跑全过+3汇总CSV为t11少样本补全合法跑后更新（t12偏差留痕）。本地归档全树 **10490/10490**（加注后复核仍全过）。
- **0发散**：全残差有限性扫描 **2225个 .res.npy 全部有限**（0 NaN/Inf）；E8冠军 **280个 .pt 权重全部有限**。
- **机龄负对照全5项**：final_summary/age_negative_controls.csv **98行=14族×7法**，含 time_only/flight_only/healthy_score_age_spearman/early_partial_spearman_given_age/dual_matched_pair_count；time_only=flight_only=1.0 如实披露（套件定义内平凡可分基线）；DS04/DS07 dual_matched=0 如实披露。all_units_merged.csv 含5项列。
- **泄漏隔离**：src/data/schema.py FORBIDDEN_XV_SUBSTRINGS（SmFan/SmLPC/SmHPC/phi/T40/P30/P45/W21/W22/W25/W31/W32/W48/W50）+ assert_admissible_channels 硬断言（禁 X_v/T/hs/elapsed/RUL/HI/_mod，仅W4+X_s14）；**prepare_windows.py:147 以 allow_leak_demo=False 调用**（01_prepare→prepare_dataset）；GasPathDataset 仅暴露 U/D/C_dyn/target（+可选h_tokens/h_global/age/F_xs），无禁输入键；异方差/学生 forward(u,c_dyn) 尺度支路不接收 y；T_eval_only 仅E3评估加载。

## ③ 方案核对5条件（PASS）

1. **E8冠军并列**：A4+B5+full_zero_withD + E8-Orig双口径 + CNN-AE + 交互回归（lagInteract_ridge）并列主对比。stats_paired_holm.csv（n=130独立机组）：lateauc_p1 A4/B5 显著胜 full_zero（+.0021/+.0037，Holm p=.0012/.0016）；B5/full_zero 显著≫ e8orig（+.059 W125/L5）/e8_ymap（+.116 W129/L1）/cnn_ae（+.161 W130/L0）/lagInteract（+.018 W121/L9）；dynerr B5胜full_zero（−.00009 p=.0205 W29/L101）。**A4 vs B5 lateauc_p1 ns（p_holm=.215）→ AGTF30不宣称旗舰优** ✓。
2. **E7阴性如实**：teacher=B5_flagship_BAD；学生/教师dynerr比1.05–1.21（精度门控>1.03未达，gate23 FAIL如实）；KD助3/4；头对头~2×（head-only），**gate23完整教师CPU实测 full_teacher_speedup=195.08×**（学生10013参纯LPV-SSM无需119M编码器，≥10×缺口已补）；禁宣称等价 ✓。
3. **E5护城河收窄**：E5b同架构（random_flowstate/random_tirex2同arch/pca_dim）Holm裁定——e5b_audit.json（DS02/DS04/HPC）sig_lateauc_pretrain_better={}（预训练无显著正增益），random_better flowstate6/tirex25；e5b_hptlpt_audit.json（HPTLPT）pretrain_better flowstate5/tirex28（W18/L0），sig_agree=true/pretrain_better_agree=true/wl_agree=true，SHA256 4997/4997。**预训练效应数据集特异（HPTLPT冷启动正、HPC中性/负），护城河收窄至flowstate/tirex2架构特异冷启动** ✓。
4. **禁三句强断言**：结果报告（E0/gate1/gate23/results/README/ARCHIVE_MANIFEST）均用实测值+标注未复现；**t15已对设计文档01/02/README（根目录+归档code/副本）加注「原始假设，实测未复现/部分达成」**（D比1.0205/X_v≈0.5/TRA4/4降但91%→23%未达），论文不得携带 ✓。
5. **P1/P2双口径LaTeX**：paper_tables/三张booktabs三线表（tab_main_summary 1126行含lateauc_p1/earlyauc_p1/lateauc_p2；tab_stats_holm 73行；tab_age_controls 99行），P1冻结128s/10-90 + P2论文60s/50-50 ✓。

## ④ 遗漏排查补做（PASS）

- **E7少样本蒸馏**：144跑已补全（t11，6预算f001–f100×2臂×4集×3种子）；边界诚实界定（学生逊教师5–21%，精度门控未达）。
- **E6/E3归档**：E3残差135 .res.npy + e3_age_controls_filled.csv（gate23，time_only/flight_only/early_partial 3项，8行）；E6 e6_age_controls_filled.csv（3项6行）+ e6_rerun.json（CPU复跑seed42 HPTLPT/DS04三臂，worst_rel≤5.5e-6 rtol1e-5，0 bad，复现性成立）。E8统一统计 all_units_merged.csv（253方法×14族38894行）含E3(C0–C4)/E6(icl三臂)/E7(student_f25代表)/E5/E4趋势变体；机龄对照E8矩阵98×5项齐全。
- **E5b预训练vs架构分离裁定**：e5b_audit.json + e5b_hptlpt_audit.json + e5b_holm_recomputed.csv + e5b_holm_4fam_recomputed.csv 齐（gate23独立重算0失配）。
- **E3权重**：e3_graph 0 .pt（图注意力挂冻结TSFM特征，按设计不存训练权重；残差+loc.json+unit.csv全，可复算）——非缺口，如实记录。

## ⑤ 问题修复（PASS）

- **设计文档三句强断言加注**（t15修复，gate23建议落地）：01/02/README 根目录+归档code/副本共6文件插入「实测核验加注」块；归档顶层SHA256SUMS相应3条目更新并复核全过。
- **e7汇总CSV跑后更新**：t12已查明留痕（gates/archive_manifest_deviations.json，old/new sha+mtime+因果），E7六件套从144逐跑忠实重建（f50对账2.49e-16）。
- 无失败/NaN/OOM：failed_tasks全0；2225残差+280权重有限；独立复算0失配。阴性如实不粉饰。

## ⑥ 归档双端校验（PASS）

- **本地** results/：10490/10490 SHA256全过（加注后复核）；6.67GB/10492文件；九阶段六件套+stage0/gates/paper_tables/final_summary/code/logs/labels/staging_scripts+4 MANIFEST。
- **Gitee** wei-xiaowei_1/tsfm-acpe experiment-minimal-verify：t12三提交（9b194e7→1cb27c4→b2a6b2c）lite 6031/6031字节级+fresh clone复核PASS；t15加注+报告补充提交（见下）。
- **大权重MANIFEST齐全**：MANIFEST_large_files.csv（4459项npy/pt 7.05G）+ MANIFEST_models.csv（114项3.25G）/prepared（158项9.18G）/cache（8项1.9G）。
- **LaTeX表+统计裁定W/T/L齐全**：3 tex + stats_paired_holm.csv（72比较，w/t/l列+Holm p+sig）+ summary_methods/age_negative_controls/tra_range_fp_audit/all_units_merged。

## ⑦ 自主关机（已执行）

- 六项核查全过后执行：`ssh root@connect.nmb1.seetacloud.com -p 33261 "poweroff || shutdown -h now || systemctl poweroff"`。
- 返回：容器无systemd（"System has not been booted with systemd"），shutdown报"Failed to talk to init daemon"，随后**连接被远端关闭**。
- 复核：再次SSH **Connection refused/timed out**；`Test-NetConnection connect.nmb1.seetacloud.com:33261` **TcpTestSucceeded=False** → 实例SSH/TCP端点已不可达（实例已停止迹象）。
- **诚实状态**：SSH关机命令已执行、端点已不可达；AutoDL容器无systemd，SSH关机非标准路径，**建议用户在AutoDL控制台最终确认实例已关机**（若控制台显示仍运行则手动点击关机）。**未谎报"已确认关机"**。归档（本地+Gitee）已在关机前完成，服务器原始产物随实例磁盘保留（删除为用户后续单独操作）。

---

## 证据文件（_t15_work/）
t15_inventory.py（完整性盘点）· t15_recompute.py + t15_recompute.json（独立复算20样本max_rel=0.0+2225残差/280权重有限）· t15_integrity2.py + .json（SHA256+机龄98×5+泄漏调用）· t15_local_full_reverify.json / t15_local_full_after_annotation.json（本地10490/10490）· update_sums_t15.py（加注后清单更新）。
服务器原始产物（e0–e8/prepared/cache/models）关机前完整保留；gate1/gate23审计证据归档于 results/gates/。