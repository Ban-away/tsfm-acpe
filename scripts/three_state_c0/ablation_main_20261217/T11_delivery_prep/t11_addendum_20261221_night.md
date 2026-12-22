# t11 汇总追加（2026-12-21 夜·Codex接管轮）

> integrator。论文由 Codex 负责，本件不编辑 TeX。统计口径：核 per_seed 主 json 收敛+产物齐备，勿仅凭 exit0；
> 发散保留；offline 诊断非正式隔离；eval_rng bitwise 复放待 offline 实际核验（未验证不称 bitwise）。

## ① 归档接管清单（逐件 SHA256+大小核验）

| 范围 | 件数 | 状态 |
|---|---|---|
| codex_tail_20261221（服务器→本地差集） | 35 | ALL_OK（根脚本 tail_queue/offline/replay123/mirror/trace42/dispatch_v2/watch_v2 + plan/events/worker0-3.log/lock + wait.log + mirror.log + summary 镜像 + replay123/CODEX_RELEASED） |
| T21_noncross_round7_DS08c 放行件 | 2 | ALL_OK（CODEX_RELEASED + first42_expected.json；8 项在队列未产出） |
| T33_MUSE留负荷（本地落盘核实） | 16 | ALL_OK（codex_raw_20261221：analysis.py/folds.csv 28折/predictions.csv 1120行/responses.csv 140分组/sources.json/方案.md + 预注册/预检/字典判定/ISOLATED_superseded.md + scripts×2） |
| T19_multiseed 首批（FAILED+15分区键npz+logs+授权标记） | 64→121+ | 首批64/64 ALL_OK；增量补齐进行中（归档器v29 PID26396并行，.part防冲突+让位机制） |
| 接续与审核说明.md | 1 | 本地保留（中文说明，20:55接续更新：watch_v2守护dispatch_v2，模拟测试14条虚拟事件已隔离至服务器isolated_scheduler_tests，正式日志已剔除） |

归档器版本核验：本地 roll_archive.py v27 SHA=459ee7fa…==服务器；PID29176已不存在，captain实例 PID26396（v29，含round7+codex_tail分组）运行中；
v27 mtime 20:10:40 < 进程启动时间，新版已加载生效。87G 充足，**勿删权重**（保留复核用新权重，含 T19 full_s123）。

## ② T19 多种子 40 位置状态（events.jsonl + per_seed 核验，非 exit0）

- **成功 4**：HPTLPT full s123（composite5 0.9471683）/ s789 / s2024 + HPTLPT no_s456 —— dispatch 20:53:50 核 per_seed 确认；
  机组 33/9/18 互斥、跨航班 0、三分区哈希重算核对（接续说明）。
- **发散 1**：HPTLPT full_s456 **ep56 NaN**（FAILED 保留，禁扩种口径延续）。
- **旧锁退出 4**（20:31:08，无结果文件）：**不按完成统计**。
- **在队**：tail_queue/dispatch_v2 补 HPTLPT no_s123/789/2024 + HPT_full_s456（4 漏跑项），随后 round7 DS08c 8 项；
  其余 HPT/LPCHPC/HPC/ALL 位置按动态分卡接续。
- **runner 缺陷记录**：t19_runner.py 末段 first42_expected 清单步骤 KeyError:'items'（主产物 config/npz/encoder/head/per_seed/p1a_eval 均已先落盘，
  崩溃仅影响清单更新步骤）——已报 Codex；产物完整性以逐件 SHA+npz 键+权重加载核验为准。
- raw_scores npz 键含 scores/y/yl/units/wt/channel_residual/val_channel/test_top3/test_all/val_top3/val_all/val_scores（三规则+验证通道齐备，逐件核验中）。

## ③ round7 DS08c 8 项（稳定性扩展）

- CODEX_RELEASED 20:37:37：DS08c × full/no × s123/456/789/2024，"fixed stability extension; 42 failure retained, no replacements"。
- **no_s42 ep69 真实失败保留**（ep68 末批 loss 356.652954 / KL 688.791504 / 重构≈355.9642，ep69 末批 NaN；
  原始 X_s/W 重扫无非有限值；双臂统计哈希前缀 ada5e9dc56f91139，窗 2089/522/35057）——offline trace42 诊断待空卡执行，非正式。
- 当前 0/8 产出（在队）。

## ④ offline 诊断（非正式隔离，不入正式结论）

- trace42（DS08c no42 至 69 轮）+ replay123（T19 full123 eval_rng 逐位复放）：idle_only_planned，正式队列后空卡执行。
- **eval_rng bitwise 复放尚未实际核验 → 不称 bitwise 一致**；replay123/CODEX_RELEASED 在案。

## ⑤ T33 原表留负荷可分性（codex_raw_20261221，独立复核通过）

- 方法：同一仿真模式内四列响应按前四列系数偏离全1向量欧氏距离排序赋类别（仅标签）；特征仅第5-8列；负荷末列仅用于分折；
  留一负荷、其余六负荷总体std/mean标准化、最近类别中心预测、固定等权欧氏距离不调参；无健康对照不算FPR；不同模式不合并；原表数值不换算单位。
- **七折均值准确率（folds.csv 28折复核）**：CF **1.0000**（7/7折全1）/ TE **0.8571** / CFTF **0.7857** / CFTE **0.7500**（min 0.5 max 1.0）；
  TF 仅一组合只报分组响应（responses.csv 140 分组）。predictions 1120 行 ✓。
- **边界**：非论文模型推理，**不可宣称模型跨域准确率/真实机组泛化**；旧 T20 推理与旧预检已隔离（ISOLATED_superseded.md），不入正式结论、不合并。

## ⑥ Gitee 轻量同步

新增文本（codex_tail 脚本/events/manifests/中文说明 + T33 codex_raw 文本 + round7 放行件 + T19_multiseed 新增文本）
同步 tsfm-acpe experiment-minimal-verify（排除 _archive_cleanup/patch/roll_archive.py；大权重仅 SHA256_MANIFEST）。
提交哈希见本轮回报（T19 增量补齐完成后一次提交）。

---

# 最终收尾（2026-12-22 09:0x，dispatch complete 09:03:20）

## ⑦ 全量终态（48 项 = success 46 + diverged 2，核 per_seed 主 json + 产物齐备，非 exit0）

- **T19_multiseed 40 位置**：38 成功 + 2 发散（HPTLPT_full_s456 **ep56** / LPCHPC_full_s123 **ep19**，FAILED 保留禁扩种）。
  变体合计 HPTLPT 7 / HPT 8 / LPCHPC 7 / HPC 8 / ALL 8；**no 臂 20 全收敛，full 臂 18 成功 + 2 FAILED**。
  臂均值（composite5，描述性）：full 0.9285（n18）/ no 0.8419（n20）；逐变体×臂 mean/std 见 full_integration/t11_full_stats_aggregate.json。
  正式配对 Holm 族待 Codex 定义放行后按预注册执行（本汇总不擅自定义检验族）。
- **round7 DS08c 8/8 全收敛**（no_s789/2024 收敛未发散）：full 0.8556±0.0526 / no 0.7835±0.0350（n4 each）；no_s42 ep69 失败保留不替换。
- **归档完整性**：T19_multiseed 服务器 450 件逐件双端 SHA256 全通过（43 件本轮补齐含 resume_state/first42_expected 修复版/.bak_before_items_repair/_history）；
  **38/38 权重可加载**（encoder 170 键 + head 10 键 + mx/sx/mw/sw/三规则阈值/eval_rng）；**38/38 raw_scores npz 可加载**且
  scores/y/yl/units/wt/channel_residual/val_channel/test_top3/test_all/val_top3/val_all/val_scores 键齐全，n 逐变体核对一致。
  round7 74 件 + codex_tail 71 件（含诊断）+ T33 16 件全 SHA 通过。
- **runner KeyError:'items' 已修**（first42_expected.json.bak_before_items_repair 在案，修复版 209273B 已归档）。

## ⑧ 诊断终态（replay123 / trace42）

- **replay123：outcome.json status=bitwise_match（rc=0）** —— T19 通道修复逐位复现验证通过，**可称 bitwise**（replay.json/run.log/checkpoints 在案）。
- **trace42：outcome.json status=nonfinite_located（rc=3）** —— 复现 DS08c no42 **ep69 batch24 forward exp_lv 溢出**：
  lv=286.77081298828125 → exp_lv=Infinity → kl/loss=Infinity（batches.jsonl 6802 行留证，含 window_indices）；根因定位完成。
  **trace42 为 review_diagnostic，待 Codex 审核**；非正式结果不替换。
- 42 旧通道隔离仅主分口径延续（T19_unit_holdout channel_recovery reproduce_allclose=False + rules 未独立标定）。

## ⑨ 待 Codex 项（最终标注）

1. T19 多种子 40 位置结果放行/检验族定义（Codex 边界）；42 旧通道隔离仅主分。
2. trace42 review_diagnostic 待 Codex 审核（exp_lv 溢出根因已定位留证）。
3. T33 原表留负荷可分性（CF 1.0/TE 0.8571/CFTF 0.7857/CFTE 0.75）非模型推理，不宣称跨域准确率；旧映射 ISOLATED 不入正式结论。
4. T20 留负荷 pending_review 延续。

## ⑩ 收尾状态

全部 GPU 实验结束（服务器训练进程 0，GPU 空闲）；本地归档全量 SHA 核验通过；Gitee 最终同步哈希见回报。
请 captain 核验结果齐全 → 报告最终总结 → **提示用户在 AutoDL 控制台关机**（captain 不执行 shutdown）→ 关机后删除巡检。

---

# Codex 10:09 归档补正（2026-12-22，本地完成，禁发车/重跑/关机/改论文）

## ⑪ 补正三项（ALL_OK）

1. **SHA256_MANIFEST 补列** nc_DS08c_no_s789.encoder.pt（SHA256=4e7ea0a4bbd6a11d…，477991067B，本地/服务器已核一致）。
   **46 对权重反向覆盖核验 92/92 通过**（T19ms 38 对 + round7 8 对 encoder+head：本地 SHA==服务器源 SHA + manifest 全覆盖无漏）。
   **根因**：漏列系 t11_lightweight_gitee.py 的 .pt/.npz mtime<180s 新鲜度守卫在最终同步时跳过仍在归档写入的该件且无补录 pass；
   roll_archive.py v29 GROUPS 含 round7、权重取回+md5 校验逻辑正常（ckpt_archived 标记在案），**非 roll_archive 遗漏**。生成器守卫已修（记录跳过件强制补录）。
2. **ds08c_manifest 刷新至 8 项**（权威 round7/first42_expected.json；旧 6 项版 .bak_6items 留存；本地+Gitee 镜像同步）；
   8 项 composite5 与 per_seed 逐一核对一致、events round7 success 8、dispatch complete 在案。
   **mirror.py 结束条件修正**（本地副本，.bak_diagonly 留存）：旧条件仅两诊断 diagnostic_exit 即退出（早于 dispatch complete 09:03:20，
   致镜像停在 6 项缺 no_s789/no_s2024）；新条件 = dispatch complete（正式队列全终态）+ 诊断完成，且终态后追加一次同步。
3. **最终状态更新**：46 成功 + 2 发散 / 122 组指标重算一致（Codex 已核）；
   **trace42 最终 nonfinite_located**（ep69 batch24 前向 exp(lv)/KL/loss 非有限，286.77 为 lv absmax，review_diagnostic 仅瞬时）；
   **replay123 bitwise_match 仅限 HPTLPT full s123**（12 数组逐字节一致，不外推）；
   待核标注 codex_pending_markers.md §6 更新（旧版 .bak_pre_1009 留存）。
   任务板 t32（8/8 实际全收敛）/t33（原口径作废、Codex 原表分析替代）处置已报 captain（integrator 不代改他人任务）。

证据：codex_1009_correction_evidence.json（92/92 覆盖 + 8 项核对 + 诊断 outcome + 根因）。
重新验收（46 对反向覆盖 + 8 项 ds08c_manifest + 全量完整性复验）后仅提交相关轻量文件至 Gitee 原分支（提交号见回报）。

## ⑫ T19_multiseed 统计修正（Codex 10:2x，旧版 .bak_pre_t19fix 留存）

- **旧错误**：n_configs=38 / completion_rate=1.0（分母只含成功配置）。
- **修正**：**计划 40 / 终态 40 / 收敛 38/40 = 95% / 真实失败 2**（HPTLPT_full_s456 ep56、LPCHPC_full_s123 ep19，FAILED 保留禁扩种）；
  **双臂有效配对 18/20**（full 臂 18 成功 + 2 FAILED，no 臂 20 全成功，同种子有效配对 18 对）。
- **同种子配对差值（full−no，18 对，描述性）**：均值 **+0.083723**，std(ddof1) 0.040800，**18/18 全为正**；
  逐对：ALL +0.0954/+0.0473/+0.0636/+0.0943（s123/456/789/2024）；HPC +0.0972/+0.0967/+0.0934/+0.1495；
  HPT +0.0439/+0.0594/+0.0297/+0.0288；HPTLPT +0.0411(s123)/+0.1095(s789)/+0.0496(s2024)；
  LPCHPC +0.1608(s456)/+0.1041(s789)/+0.1425(s2024)。
- **口径标注**：full n18 / no n20 各自均值为描述性（0.9285/0.8419），**不同分母不可直接比较均值差**；
  上述配对差值为同种子描述性汇总，**非配对检验**；正式配对 Holm 族待 Codex 定义，不擅自。
  逐变体×臂 mean/std 保留并标注分母（sub_stats_descriptive）。全组 completion_rate_planned=收敛/计划(configs+FAILED) 统一修正。
- **T24 增量**：Codex 10:14 更新分析包至 **9 数据集（+DS08c round7）**，fixed_fpr/gains/p99 CSV 扩容 + verification_ds08c.json 新增，随本次轻量同步入库。
- **镜像修复跟进**：本地 summary/ds08c_manifest.json = 8 项最新版 SHA **af2ae032…**（==服务器==round7 权威清单）；
  mirror.py = Codex 修好版 SHA **4524f401…**（==服务器，结束条件=dispatch complete+诊断完成）；旧 6 项版与旧 mirror .bak 留存。

## ⑬ 叙述修正与最终版固定（Codex 10:2x 完整性修正指令）

- **叙述修正**：提交 9b5bf70（rebase 后 6a45992）说明中"完整性复验全通过"**不准确**——该提交时点复验实为 **3986/3988**
  （2 项不一致 = T24 报告 §18/§19 更新版 + README，Codex 并发更新致快照滞后）。
  修复后提交 **6c0dbd7** 复验 **3988/3988 全通过 0 mismatch 0 missing**（full_integrity_reverify.json 已更新为最终版）。
  历史提交不改写（不强推）；远端 d92a8c2（Codex T24 DS08c 增量 + results/补充材料）内容保留，本地 rebase 无冲突增量提交。
- **两件最终版固定（auditor 最新增量版，2180/436/1130 行九子集）**：
  - P1离线补充分析报告_2026-12-20.md：38260B，SHA256 **7e0ad2b891cb907d…**（含 §18 DS08c round7 四对 + §19 Gitee 归档）
  - README.md：5354B，SHA256 **36016731ca2ba31a…**
  - 两件已同步 Gitee worktree 且 SHA256_MANIFEST 条目与当前源一致（manifest_match=True）；
    CSV 行数 fixed_fpr 2180 / p99 436 / gains 1130，summary 九数据集（+DS08c）✓。
- 合并补正全项在案：manifest 纳入 no_s789.encoder（4e7ea0a4…）+ 46 对权重 92/92 反向覆盖 + ds08c_manifest 8 项 af2ae032 +
  mirror.py 4524f401 + T19ms 统计修正（计划40/终态40/95%/失败2/配对18对均值+0.083723 描述性）+ T24 round7 增量。