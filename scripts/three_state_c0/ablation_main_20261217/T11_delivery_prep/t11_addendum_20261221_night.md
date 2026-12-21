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