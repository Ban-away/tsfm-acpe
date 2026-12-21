# t30 报告：DS03_no_s456 失败三件归档 + 日志损坏标注 + 缓存核查（ALL_OK）

> integrator，2026-12-21 05:4x。attempt 6baf9443。保留原件不拼造，未清理任何副本，未新增GPU/重训。

## ① 失败三件（T21_noncross_round6_N1，逐件大小+SHA256校验通过）

| 件 | 大小(B) | SHA256 |
|---|---|---|
| logs/nc_DS03_no_s456.log | 811 | 44b440cfe2de9c7e13fa39c5bbf8ba0a659fac7c9e810b4b1c625048b9eb1140 |
| per_seed/nc_DS03_no_s456.FAILED.json | 3802 | e39af795c22f7507bd6e57317c54d075c6a9966cf196015186bd3a61632fc79c |
| per_seed/nc_DS03_no_s456.outer_exit.json | 212 | 93d43aa773d3267545fd0fcca8b6e2667bbedf212791fdae529f911cb30e4cee |

内容核实：FAILED diverged_epoch=**65**、final_loss=**nan**、status=diverged（no-film不稳定同类，禁扩种）；
outer_exit_code=**3**（05:30:02，note：p0_ncm详细FAILED保留不覆盖，外层退出码另存）。
log/FAILED 归档进程轻量同步已取回（SHA核对一致），outer_exit 本次补齐——三件齐。

## ② 日志双写损坏标注（原件保留，不拼造）

UTF8严格解码扫描11份终态日志：**6份断裂**（各1处invalid continuation byte，位于开头official_check区offset 71–75，被外层exit双写覆盖；official_check文本仍在，替换字符各1个）：
- round5：nc_DS01_full_s2024（err@74）、no_s123（@71）、no_s2024（@71–73）、no_s456（@71）、no_s789（@71）
- round6：nc_DS03_no_s456.log（@71，失败日志）

完好5份：round5 full_s123/s456/s789、round6 full_s123/s456。
损坏状态已写入 manifest supp_t30.log_corruption（6条，含错误位置/上下文repr/替换字符数），complete/archived_at 原值保留。

## ③ 缓存日志过期核查（round6在训4项）

本地缓存 vs 服务器当前SHA256：**nc_DS03_full_s789.log 过期→已重取**（重取后哈希与服务器一致，取回期间无增长）；
full_s2024 / no_s123 / no_s789 三份新鲜一致。在训日志为快照，终态后归档进程按大小/sha重取。
round5 全8份终态日志哈希与服务器一致（no×4已由归档进程补齐，无漏补）。

## ④ roll_archive 失败分支覆盖核实

现失败分支 files 仅 `("per_seed", f"{tag}.FAILED.json")` —— **covers_log=False、covers_outer_exit=False**，
确认漏日志/outer_exit（captain待修加两件；t30已手动补齐DS03_no_s456）。

## ⑤ 其他

- round6 其余在训项（full_s2024/s789、no_s123/s789）未触碰训练；4个p0_ncm运行中。
- 未清理任何服务器/本地副本；T19/T24 状态不变。
- 证据：`t30_evidence.json`（三件SHA+FAILED/outer_exit内容+11份损坏扫描+4份 staleness+失败分支核查+manifest stamps）。

## ⑥ 增量（Codex 07:33②，07:4x 执行）：18份终态日志双类别独立标注

截至07:33终态日志共**18份**（round5 DS01×8 + round6 DS03×8含失败日志 + DS05 full_s123/s456×2）。
逐份与服务器当前SHA256增量校验（全部一致，新终态7份归档进程已取回、本地核验通过），两类独立标注：

- **【首行覆盖】18/18**：exit插入首行（`exit=0 时间戳`），official_check首行被截断（reason字符串未闭合）。
- **【编码断裂】10/18**（t30原标6份 + 新增4份 DS03 full_s2024/no_s123/no_s789/no_s2024）：
  round5：full_s2024、no_s123/s456/s789/s2024（5份）；
  round6：DS03 full_s2024、no_s123/s456（失败日志）/s789/s2024（5份）。
  各1处invalid continuation byte@开头official_check区，替换字符各1个。
- 完好（仅首行覆盖、无编码断裂）8份：round5 full_s123/456/789、round6 DS03 full_s123/456/789、DS05 full_s123/s456。
- manifest supp_t30.log_corruption 更新18条（first_line_overwrite/official_check_truncated/exit_insertion/encoding_break/encoding_errors/replacement_chars/line1_repr），complete/archived_at原值保留；失败三件字段不受影响。
- 在训快照核查（DS05 full_s2024/s789、no_s123/s456）：no_s123过期已重取，其余3份新鲜。
- PID90281未触碰（旧版待自然加载）；原件保留不拼造；未清理。
- 证据：`t30_incremental_evidence.json`（18份双类别扫描+SHA+4份staleness+stamps）。

## ⑦ 增量第二轮（Codex 09:35②，09:4x 执行）：27份终态全覆盖

核查脚本已改为**按实际完成清单动态发现**（per_seed 主tag .json/.FAILED.json → logs/{tag}.log；有log无终态per_seed=在训），
每轮归档后重跑即增量补标，避免重复漏标（不重启调度器PID90281）。

- 终态 **27份**（round5 DS01×8 + round6 DS03×8 + DS05×8 + DS06 full_s123/s456/s789×3），SHA256增量校验全一致（归档进程已取回）。
- **【首行覆盖】27/27**；**【编码断裂】15/27** = 前10份 + 新增5份（DS05 full_s2024、no_s123/s2024/s456/s789）。
- 断裂15份清单：round5 full_s2024+no×4（5）；round6 DS03 full_s2024+no×4（5）；DS05 full_s2024+no×4（5）。
- manifest supp_t30.log_corruption 覆盖27条（26条既有entry更新 + DS06_full_s789预标注entry[pending_archiver_complete]，
  归档进程补complete后由增量脚本重标）；complete/archived_at原值保留。
- 在训4份（DS06 full_s2024、no_s123/s456/s789）快照新鲜；原件保留不拼造；未清理。
- 证据：`t30_incremental_evidence.json`（已更新为27份全量扫描+动态发现清单+stamps）。

## ⑧ 增量第三轮（Codex 11:37②，11:4x 执行）：35份本批核齐

复用 t30_incremental.py 动态发现（按实际完成清单）：终态 **35份**（round5 DS01×8 + round6 DS03×8 + DS05×8 + DS06×8 + DS08a full_s123/s456/s789×3），
SHA256增量校验全一致（already_current，归档进程已取回）。

- **【首行覆盖】35/35**；**【编码断裂】20/35** = 前15 + 新增5（DS06 full_s2024、no_s123/s2024/s456/s789）。
- 断裂20份清单：DS01 full_s2024+no×4（5）；DS03 full_s2024+no×4（5）；DS05 full_s2024+no×4（5）；DS06 full_s2024+no×4（5）。
- manifest 补9条标记：新增8终态（DS06 full_s2024/no×4、DS08a full×3）+ DS06_full_s789 重标
  （其09:48归档complete时替换了预标注entry致supp丢失，本轮重标恢复——印证"归档后重跑增量"机制必要性）。
  覆盖35条，complete/archived_at原值保留。
- **新失败run三件补齐**：nc_DS06_no_s789 ep92 NaN发散（outer_exit_code=3，09:48:47），
  三件SHA256校验通过：FAILED 5036B(fea0fa8a…)/outer_exit 212B(654587c4…)/log 790B(d7c15150…)，manifest已记failure_trio_archived。
- 在训4份（DS08a full_s2024、no_s123/s456/s789）快照新鲜；PID90281未重启；原件保留不修改不拼造；未清理。
- 证据：`t30_incremental_evidence.json`（35份全量+动态发现清单+stamps+DS06_no_s789三件）。

## ⑨ 增量第四轮（Codex 13:41，13:5x 执行）：40份核齐 + 诊断/恢复原件归档

**日志**：动态发现终态40份（+DS08a full_s2024/no×4、DS06末批），SHA增量校验全一致；
【首行覆盖】40/40、【编码断裂】25/40（新增5=DS08a full_s2024+no×4）；manifest supp_t30覆盖40条无缺失。

**诊断/恢复原件本地归档补齐（250件/3.51GB，逐件大小+SHA256校验250/250通过）**：
- `DS04_456_diag/`（t25，2.7G）：diag_batches 200份批记录JSON（full/no×ep1-50×b0/b20）+2×last_ckpt.pt（各1.43GB）
  +3 logs+4 per_seed（diag_summary×2+outer_exit×2）+summary/diag_duplicate_launch_isolation.json
  （重复launch隔离标记：12:32 GPU2首进程+12:34 GPU3第二次共享输出，exit0仅第二次，按PID/时间/批次/哈希核归属）。
- `G4_repr_diag/`（t26，465M）：ep1_b0+**first_anomaly（ep1 batch2✓，含RNG四态+recoverable_ckpt）**+last_ckpt.pt（486MB）+outer.log+outer_exit+diag_summary。
- `T19_unit_holdout/channel_recovery/`（154M）：**10×_channel.npz+10×_recovery.json**+14 logs；
  **10份recovery.json均 reproduce_allclose=False + rules_isolation_note（三规则共用orig.val标定，非独立）——scores_max不allclose隔离标记已同步本地**。
- 证据：`t30_diag_recovery_evidence.json`（逐件SHA+内容核验）。

## ⑩ T17日志旁路留存+OOM证据（Codex 13:42指令，13:54执行）

- **12份日志旁路留存**（11×leave{u}_s{s}.outer.log+schedule.log）：服务器端cp -p至 `T17_loo/_log_preserve/`
  （TS=20261221_135442，按tag+时间戳命名，不动现有链不截断不覆盖），本地同路径归档，**逐件SHA256校验12/12通过**。
- **OOM失败证据**：schedule.log含**10条exit=1**（gpu1/gpu3链，13:35-13:36）；8份outer.log含CUDA OOM traceback原文；
  全部随留存件哈希固定（清单SHA256SUMS_20261221_135442.txt）。
- **15唯一tag验收状态**：leave{2,5,10,16,18}×{42,123,456}=15；当前configs/per_seed/raw_scores/checkpoints均空，
  **0/15产出**（在训Ep~50-100/300，3个p0_ncm运行中）；验收须按唯一tag主json收敛+完整产物，勿仅统计exit（exit0跳过进程不算成功）；
  重叠tag（leave10_s456/leave16_s456/leave18_s123/leave18_s456）多次尝试分别留痕（本次留存为当前尝试快照，OOM尝试记录在schedule.log）。
- **容量预警**：服务器空闲8.23GiB（8840310784B）< v20阈值8.59GiB → 滚动归档删已校验ckpt生效中；
  15项×0.5GiB上界+1GiB=8.5GiB > 当前空闲，紧张；roll_archive v20（PID42732）运行中未触碰；原始结果未确认不可删。
- 证据：`t17_log_preserve_evidence.json`+`t17_preserve_report.json`（服务器端留存清单+源mtime+哈希）。