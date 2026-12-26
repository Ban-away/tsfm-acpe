# A4验证交付_1226 归档框架

> 构建：integrator（t3, attempt 2c96ed41）· 2026-12-26 · 依据《A4补充实验与修复任务书.md》§8
> 远端源：connect.nmb1.seetacloud.com:33261:/root/autodl-tmp/a4_verify_1226（本轮唯一新增输出目录）
> 只读来源：/root/autodl-tmp/gemini_exp_1225（code/prepared/labels/cache/e8_champions/e1_attention_physics/e2_slow_fast）与本地 Gemini方案改造_20261225/results（原归档，只读，不覆盖）

## 目录结构与预期内容
| 目录 | 预期内容 | 来源 |
|---|---|---|
| 00_manifest/ | 总清单、位置清单（REUSE/READY/RUNNING/DONE/FAILED/INVALID）、大文件与仅远端资产 MANIFEST | runner 位置清单 + integrator 再生 |
| 01_配置与代码快照/ | 本轮新脚本（从已核验快照派生）、运行命令、环境快照、数据/代码指纹、与源快照 diff | runner |
| 02_原始日志/ | 调度器与五卡工作进程日志、心跳、首批真实训练日志、缓存构建日志（逐字，不覆盖） | runner |
| 03_逐轮损失/ | 每位置 12 轮 train/val 损失、最佳轮次、验证损失、初始参数摘要、采样序列摘要 | runner |
| 04_逐种子权重与残差/ | R/N/K/Q/V/M 各位置 .pt 权重与 .res.npy 残差（大二进制仅本地，Gitee 只入 MANIFEST） | runner |
| 05_分机组指标/ | 逐机组 unit_metrics（dynerr、五响应物理量误差、fp100、by10/by20、clean10、延迟） | runner + auditor |
| 06_失败记录/ | failed_tasks 台账：真实失败完整计入，技术故障重试留原日志与原因 | runner |
| 07_主对比表/ | A4 vs R/N/M/V/K/Q 与同阶段 A4 vs A3；四集等权首表、机组等权、NC/AGTF30 分组；Holm 校正 | auditor |
| 08_同轨迹与机龄分析/ | NC_matched_flights 对齐、AGTF30 四路输入整航班哈希重算、机龄负对照、轨迹分层 | auditor |
| 09_修复前后差异/ | F01–F10 逐项修复前后对照（含 audit.py 复算参照）、无效项撤回记录 | auditor |
| 10_离线干预与统计/ | §7 离线验证：大幅调节切分、注意力时距/通道权重、token 置零/打乱敏感性、误报预算、P1/P2 分层、机制对照表 | auditor |
| 11_中文结论/ | 中文结论（区分既有结果与本轮结果，阴性如实） | integrator 汇总 runner/auditor |
| tools/ | 回传核验与 SHA256 工具（本框架自带） | integrator |
| _核验报告/ | 双端文件数/大小/哈希比对、关键权重加载核验证据 | integrator |

## 复用基线（不重训，只读引用）
- E8_final/e8_champions：A4 完整、full_zero_withD、B5、lagInteract_ridge（共同三种子 42/123/789；五种子另列）。
- E1_attention_physics：A3_plusDQK（去符号）、A0/A1/A2/A5/A6、同阶段 E1 A4（不与 E8 混平均）。
- E2_slow_fast：B0–B4（含 B4 已有残差）。
- E0_baselines/c2_masked、E3–E7、e8_orig_eval：按任务书 §4.1 限制引用。
以上原归档位于 ../Gemini方案改造_20261225/results/（SHA256SUMS.txt 已固化），本目录只新增引用与差异记录，不改写原件。

## 核验与同步策略
1. runner/auditor 产出回传本地后，用 tools/verify_transfer.py 对照远端清单逐文件核验文件数、字节数、SHA256；报告落 _核验报告/。
2. 关键权重加载核验在服务器端执行（tools/remote_weight_check.py，torch.load + 有限性检查），输出 JSON 证据回传归档；本地不安装 torch。
3. 定稿时 tools/make_sha256.py 再生顶层 SHA256SUMS.txt 与 MANIFEST_large_files.csv。
4. Gitee：gitee.com/wei-xiaowei_1/tsfm-acpe 分支 experiment-minimal-verify → results/a4_verify_1226/（lite：全部文本证据 + MANIFEST；.pt/.npy/.npz 大二进制不入仓库，仅 SHA256 清单）。本地工作副本沿用 ../Gemini方案改造_20261225/_t12_work/tsfm-acpe（只新增 results/a4_verify_1226/ 路径，不动既有归档路径）。
5. 原始证据不覆盖：重传/修复件以新文件名或子目录留痕；交付报告（交付报告_1226.md）逐项注明完成/复用/失败/缺失原因。
6. 口令、令牌、私钥内容一律不写入交付物（SSH 主机/端口与密钥文件路径属连接元数据，可记录）。

## 现状（2026-12-26 09:3x，runner+auditor 已归档核验整合）
- runner t1 完成：72/72 新臂（R/N/K/Q/V/M×4集×3种子）+48/48 复用，零失败。
- 首批回传 612 文件双端逐文件 SHA256 全过；run.json 内嵌哈希 216/216 独立复核全过；复用 48 位置三方对账全过（原归档只读）。
- 远端权重加载核验 72/72（torch 2.8.0+cu128，递归张量有限性全过）；残差 120/120 有限。
- auditor t2 完成：F01–F10+离线干预+七对 Holm+机龄/泄漏审计 60 件，manifest 独立复验 60/60 全过（交付报告哈希偏差经 auditor 修正留痕）；auditor_cpu 远端工作快照 79 件回传核验全过；独立复算目录快照 40 件入 09。
- runner 09:07 收尾更新 7 件版本化归档（closeout_0907/，防重启守卫，不覆盖首批原件）；verified_final.json manual_first=1 证实首跑日志缺失原因。
- cache/（1.8G 可再生）仅 MANIFEST_remote_only（16 件 SHA256）。
- 中文结论：11_中文结论/中文结论_1226.md（预训练不可替代不成立、符号独立作用支持、整体设计 dynerr 支持不足、估计与检测分开）。
- 缺失如实记录：逐轮损失曲线、DS02.A4_de_Q_s42 作业日志、F07 GPU 显存、F09 目标域全量、§7.1/7.2 部分离线分析——见交付报告§四与中文结论§五。
- 顶层 SHA256SUMS.txt 覆盖本地全树（除 _核验报告/ 与自身）；Gitee lite 内 SHA256SUMS.txt 仅覆盖 lite 文本件，SHA256SUMS_full_local.txt 为本地全树清单副本。
