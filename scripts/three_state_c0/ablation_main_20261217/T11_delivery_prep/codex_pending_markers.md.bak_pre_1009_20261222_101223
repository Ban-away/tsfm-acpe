# 待 Codex 放行/复核项标注（t11 整合，仅标注现状，不擅自放行）

> integrator，2026-12-21。以下均为 Codex 放行边界，整合交付仅收录已放行/已验收结果并标注现状。

## 1. T19 整机（T19_unit_holdout）——隔离标记 + rules 未独立标定，待复核方案

- 已放行范围：CODEX_RELEASED（Codex 16:02 核定，2026-12-20 16:12）仅 **seed42**，5变体×full/no 共10项，`forbid_other_seeds=true`。
- **channel_recovery 10份 `_recovery.json` 均 `reproduce_allclose=False`**，且 `rules_calibration_status=not_independent_calibration`
  （三规则 max/top3/all_channel 共用 orig.val 标定，非独立）——scores_max 不 allclose 隔离标记已同步本地归档（t30）。
- **现状：不放行多种子、不放行 rules 独立结论**；待 Codex 复核方案（独立标定/隔离处置）后另行放行。
- T19_AGTF30 旧轮 9成功+1失败（HPC_no）已归档；HPC/ALL 复算通过但通道误差+归档未齐口径下继续不放行（Codex 05:34 指令延续）。

## 2. T20_MUSE 留负荷——pending_review

- auditor 只读核对（2026-12-21 15:36）：**留负荷（leave-load-out）独立产物不存在**
  （raw_scores/per_seed/summary/t20_score.py 均无 hold-out 负荷划分；by_load 仅同负荷分层）。
- 已验收范围：5模拟工况+real × s42/123 共12项（t20_summary.json）。
- **现状：留负荷标 pending_review，待 Codex 决定补实验或降级表述**；整合不将其计入已验收结论。

## 3. DS08c / T19 多种子——未放行

- round6 CODEX_RELEASED 明确 `forbid_DS08c=true`、`forbid_T19=true`、`forbid_rerun_seed42=true`（scoped release 仅 DS03/05/06/08a × s123/456/789/2024）。
- DS08c 仅 round4 s42 首种子（full 收敛、**no_s42 发散 FAILED+outer_exit 在案**）；多种子未放行。
- **现状：DS08c/T19 多种子结果不纳入正式汇总**，仅登记现状与失败证据。

## 4. 其他边界（延续有效）

- no-film 不稳定同类发散（DS02 no123 / DS03 no456 / DS04 no456 / DS06 no789 / DS08c no42 等）**禁扩种**，失败终态保留。
- T17 验收按 **15 唯一 tag**（四 bash 链 19 位置含 4 重叠；exit0 跳过进程不算成功）；重叠 tag 多次尝试已分别留痕（_log_preserve 12件 + OOM exit1×10）。
- 论文 TeX 由 Codex 负责：本整合不编辑/不编译/不画图/不覆盖 manuscript。

## 5. 最终更新（2026-12-22 09:0x，dispatch complete 46成功+2发散）

- **replay123 bitwise_match 已验证**（outcome.json rc=0）——T19 通道修复逐位复现可称 bitwise；此前"未核验不称 bitwise"限制解除。
- **trace42 = review_diagnostic 待 Codex 审核**：no42 ep69 batch24 exp_lv 溢出根因已定位（lv 286.77→inf，batches.jsonl 6802 行留证）；非正式不替换结果。
- **T19 多种子 40 位置**（38成功+2发散 HPTLPT_full_s456 ep56 / LPCHPC_full_s123 ep19）：结果与检验族放行属 Codex 边界；42 旧通道隔离仅主分口径延续。
- **round7 DS08c 8/8 全收敛**（no_s42 ep69 失败保留不替换）；T33 非模型推理不宣称跨域；T20 留负荷 pending_review 延续。