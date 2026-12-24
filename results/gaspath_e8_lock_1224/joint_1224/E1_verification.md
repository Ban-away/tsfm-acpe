# E1 完整性复核报告（CPU 独立审计）

- 审计人：auditor（团队 gaspath-e8-lock-1224，任务 t1）
- 日期：2026-12-24
- 环境：本地 Windows，Python 3.13.12 / numpy 2.3.5 / pandas 3.0.3 / torch 2.14.1+cpu（纯 CPU，未占 GPU）
- 审计脚本：[audit_e1.py](audit_e1.py)；控制台记录 [audit_e1_console.log](audit_e1_console.log)；结构化结果 [E1_audit_results.json](E1_audit_results.json)
- 结论：**E1 放行条件全部满足，failed 清单为空**。冻结协议见 [frozen_protocol.json](frozen_protocol.json)。

## 一、复核范围与放行条件

按任务书 E1：四臂（base 基础 / q 条件查询 / c 恒定历史参照 / both 联合）× 4 数据集（DS02/DS04/HPC/HPTLPT）× 3 种子（42/123/789），共 48 组训练。放行条件：三种子全部完成、窗口数量正确、所有输出有限、结果表可由脚本重算。

## 二、逐项核验结果

### ① 权重与残差齐全、互斥领取无残留 —— 通过

- 48 个 `{f}.{mode}_{seed}.pt` 与 48 个同名测试残差 `.npy` 全部存在（4×4×3）。
- 附加：DS02/DS04 的 24 个 `train_*.npy` 健康训练残差齐全（recover.py 产物）。HPC/HPTLPT 未归档训练残差，属预期（recover 仅对 N-CMAPSS 执行），不影响放行条件；其训练窗数量由日志与航班清单核验（见②）。
- 目录与五个归档（DS02/DS04/HPC/HPTLPT/results.tgz）内均无 `.claim`、`.tmp` 残留。
- 五个归档 SHA-256 全部与 sidecar 一致；逐成员字节比对，归档内每个文件与本地文件完全一致。
- 互斥领取证据：run0–run4.log 覆盖 11 个（数据集,种子）组合；HPTLPT 种子 789 由 split0–split3.log 按 `split.<mode>.claim` 分臂领取（both/c/q/base 各一次），split4.log 启动时无剩余任务直接 DONE，证明无重复训练。

### ② 窗口数量正确（全量健康训练窗）—— 通过

按 prep.py 规则（每航班 ends=arange(b+127, b+n, 60)，不跨航班）从航班清单 JSON 独立重算，并与 meta.npz、训练日志、缓存日志、残差形状四方交叉核对：

| 数据集 | 训练窗（全量健康） | 验证窗 | 测试窗 | 训练机组 | 验证机组 | 测试机组 |
|---|---:|---:|---:|---|---|---|
| DS02 | 12569 | 3194 | 33258 | 2,5,10,16 | 18 | 11,14,15,20 |
| DS04 | 17593 | 3716 | 59489 | 1–5 | 6 | 7–10 |
| HPC | 104625 | 28579 | 208043 | 33 台 | 9 台 | 18 台 |
| HPTLPT | 108523 | 29218 | 193327 | 33 台 | 9 台 | 18 台 |

- 12 个 `start {f} {seed} {n}` 日志行的 n 全部等于上表训练窗数（含 split 系列）。
- 缓存 ready 总数 = 训练+验证+测试：DS02 49021、DS04 80798、HPC 341247、HPTLPT 331068，全部吻合。
- 48 个测试残差形状均为 (验证+测试窗数, 5)；DS02/DS04 的 24 个训练残差形状均为 (训练窗数, 5)。
- 训练/验证窗健康标签全为 1（健康）；验证窗无退化记录；三组机组互斥；dyn_1360226 与 role_pilot_0040422 的航班 JSON 逐字节一致。
- recover02/04.log：24 组已存权重对前 512 条验证残差复算，最大偏差 0.0（<1e-6）。
- 说明：feat.py 的 3000 窗抽样断言属于上轮 PCA 特征实验（verify_4330039 顺序），E1 训练（joint.py/split.py）使用全量健康训练窗，两者不冲突；本轮已按全量口径核验。

### ③ 所有输出有限 —— 通过

- joint_1224 内全部 74 个 `.npy`（48 测试残差 + 24 训练残差 + 2 truth）与 4 个 `.npz`（DS02/DS04 env、sensor 的 e/mean/sd/beta 全部数组）逐元素有限，无 NaN/Inf。
- 48 个 `.pt` 以 torch.load(weights_only=True) 加载，全部权重张量有限；epoch∈[1,8]、val 有限（逐组明细见 E1_audit_results.json 的 pt_summary）。

### ④ 结果表可由脚本从残差重算 —— 通过（7/7 张表）

在硬链接沙箱 `_e1_audit_tmp` 中以 `pd.DataFrame.to_csv` 替换为比对器（容差与 verify.py 相同：rtol=1e-6, atol=1e-8, check_dtype=False）重跑原脚本，归档 CSV 未被改写：

| 表 | 重算脚本 | 行数 | 结果 |
|---|---|---:|---|
| final_unit.csv | evaljoint.py final DS02 DS04 HPC HPTLPT | 1100 | 一致 |
| final.csv | 同上 | 52 | 一致 |
| AGunit.csv | detect.py AG HPC HPTLPT | 2016 | 一致 |
| AG.csv | 同上 | 112 | 一致 |
| NCunit.csv | detect.py NC DS02 DS04 | 832 | 一致 |
| NC.csv | 同上 | 208 | 一致 |
| combination.csv | combine.py | 56 | 一致 |

覆盖任务要求的全部指标：健康误差 err、大幅调节误差 dynerr、低幅误差 lowerr、初期 AUC earlyauc、每百小时误报 fp100、退化后 10h/20h 检出 by10/by20（及 clean10/clean20、首次报警 hours、阈值 thr）。

重算依赖（均已在本地归档核对）：dyn_1360226/{f}.meta.npz、role_pilot_0040422/{f}.json、verify_4330039/{f}.range.npz 与 {f}.jointReg.npy、stage5_1224/{f}.full-zero/full-scale_{42,123,789}.npy、joint_1224 残差与 DS02/DS04 env/sensor/truth。

**透明性说明（两处重建，均已验证）**：
1. 本地归档不含 dyn_1360226/{f}.npz 原始窗口数组（dyn.tgz 仅含 meta/coef）。NC 重算所需的 DS02/DS04 全窗 `info` 按 prep.py 的构造规则从航班 JSON 逐字段重建，并先通过服务器端同款断言（重建 info 的验证+测试子序列与 meta['info'] 逐元素相等）后才使用；HPC/HPTLPT（AG 表）完全不依赖该文件。
2. AGTF30 航班 JSON 中验证航班与训练航班在 dev 段内交错，属 prep.py 迭代顺序的忠实反映，不影响正确性（以 meta 相等断言为准）。

## 三、与服务器端校验记录的关系

服务器端 verification.txt（SHA OK、48 权重残差 OK、final/combination 重算 OK）与本次本地独立审计结论一致；本次额外重算了 AG/AGunit/NC/NCunit 四张表并核验了窗口数量、健康标签、机组互斥与训练日志。

## 四、failed 清单（交 runner 补）

**空。** 无缺失或不符项，无需 runner 补训。

非阻塞备忘（不构成 failed）：
- HPC/HPTLPT 无 train_*.npy 训练残差归档（recover 仅对 DS02/DS04 执行）；若 E8 需要 AGTF30 训练残差做同口径诊断，可在服务器按 recover.py 补算，不影响 E1 放行。
- 本地缺 dyn_1360226/{f}.npz 原始窗口数组；E8 在服务器原目录训练不受影响，若需本地重建窗口须按 prep.py+原始 H5 执行并核对 meta。
- 审计沙箱 `_e1_audit_tmp` 为硬链接+2 个重建 info npz，审计完成后已清理；重跑 `python audit_e1.py` 可自动重建。

## 五、冻结协议与锁定条件状态

[frozen_protocol.json](frozen_protocol.json) 已冻结：机组划分、输入变量（alt/Mach/T2/TRA 或 N1_target）、健康响应（Wf/T50/T30/Ps30/Nf）、128 点窗+60 秒判断间隔+不跨航班、全量健康训练窗、归一化与静态基准（meta.npz）、阈值仅健康验证机组 P99（higher）、连续三次越限合并报警+航班边界清零、每百小时 6000 点折算、先种子后机组等权汇总；并明确 AG/NC 的航班级规则为探索性、不得作为冻结报警规则。

任务书 §4 六条锁定条件当前状态：条件 2（机龄负对照已报告）、4（报警规则冻结）、5（权重与结果脚本校验）满足；条件 1（DS02/DS04 公平比较 E2）、3（原方案严格复现 E8）未完成；条件 6 持续遵守。**独立验证保持 HOLD。**

## 六、如实报告的限制（不夸大早期检测）

- DS04 初期 AUC≈.495（近随机）；仅累计运行时间对照即达 4/4 无误报及时检出。DS04 健康期→退化后 10h 扣除时间项后相关：联合 −.177、外接 −.290（age_1224/机龄与误报验证报告.md）。机龄混淆未排除，不得把高检出率表述为气路识别能力。
- DS02 健康期误报未解决；零误报约束下仅 1/4 台及时检出。
- 联合模型健康误差优于本轮 base（降幅 8.28%/4.22%/17.17%/19.36%），但仍高于上轮外接恒定参照（full-zero/full-scale），结构未锁定，待 E2/E8。
- 同机组窗口时间相关，机组才是统计单位；44 台测试机组的差值不能当独立样本做显著性断言。