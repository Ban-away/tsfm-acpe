# t29 报告：归档补正（T19 _test_keys ×10 + round5 日志回填）ALL_OK

> integrator，2026-12-21 03:4x。attempt 2ba92396。原单补正，保留原归档记录，未清理任何副本，未新增GPU/重训。

## ① T19_unit_holdout _test_keys.npz 补传 10/10（远端10→本地10）

逐件大小+SHA256校验通过（服务器03:4x实测期望值）；同变体 full/no 哈希相同（共享留出划分）：

| 变体 | 大小(B) | SHA256 | test_keys数 |
|---|---|---|---|
| HPTLPT full/no | 1321303 | 27ecc929e94027f8… | 194143 |
| HPT full/no | 1236028 | 9df30b8b96c2abfe… | 181970 |
| LPCHPC full/no | 1570214 | f270180f634b23d8… | 229675 |
| HPC full/no | 1424844 | 783ac4af39eeb451… | 208923 |
| ALL full/no | 1480722 | ec885ea6bda52c26… | 216902 |

**恢复验证**：npz 全部可加载（键 test_keys，object 数组 (N,2)=(unit,wt) 窗键，allow_pickle 因对象数组；文件先经SHA256校验来源可信）；
**强交叉核对 10/10 MATCH**：test_keys 数 == raw_scores npz n_test == per_seed 混淆矩阵 TP+FP+FN+TN 总数。

## ② round5_DS01 logs/{tag}.log 回填（已终态 full×4）

| 日志 | 大小(B) | SHA256(前16) | 非空 |
|---|---|---|---|
| nc_DS01_full_s123.log | 1466 | 0fccc6dd554b77da | ✓1324字符 |
| nc_DS01_full_s456.log | 1463 | 08d0b1015fea2752 | ✓1321字符 |
| nc_DS01_full_s789.log | 1465 | ae60079eea7ba0ba | ✓1323字符 |
| nc_DS01_full_s2024.log | 1464 | 615110bddf3e281e | ✓1322字符 |

内容含 labels v2 official_check（DS01无官方划分，applicable=False 如实记录）+训练日志。
round5 no×4 在训（无per_seed终态）未回填；round6_N1 空（仅waiter.log）无可回填——captain已修is_sched，未来项require {tag}.log。

## ③ 归档记录与覆盖

- manifest 仅**追加 supp_t29 字段**（11条：T19×10 + round5 full_s123），complete/archived_at/ckpt_archived 原值保留未重置。
- round5 full_s456/789/2024 尚未入manifest（归档进程后续标记）；本地日志已就位且大小一致，归档按大小跳过不会重复下载。
- 覆盖核查：T19 _test_keys 本地 10/10 ✓；round5 已终态full日志 4/4 非空 ✓；round6 待训练产出。
- **未清理任何服务器/本地副本**；T19 HPC/ALL 放行状态不变（通道误差+归档未齐继续不放行，本任务仅补归档不做放行判定）；T24 未重做。

证据：`t29_backfill_evidence.json`（逐件SHA+恢复验证+强交叉核对+日志非空+manifest stamps）。