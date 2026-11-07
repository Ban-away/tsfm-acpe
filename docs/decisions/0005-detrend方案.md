# ADR-0005：detrend 方案——bin_mean（已验证）与 linear（docx 表述）并存，E03 定夺

- 状态：待 E03 网格定夺（2026-10-27 记录）
- 背景：最终版 docx §三(一)④ 表述为"对评分序列做**早期线性去趋势**"；而 pilot v4c 实际验证的实现是**按工况箱减早期均值**（bin_mean，`legacy/pilot/pilot_v3.py` L121–126）。两者都满足 docx 的目的陈述（"使健康窗分数以 0 为中心"），但数值行为不同：bin_mean 保留箱内时间趋势，linear 扣除全局线性趋势。
- 决定：
  1. 代码同时实现三种模式：`none` / `bin_mean` / `linear`（`branches/q_baseline.py`），配置项 `q.detrend`；
  2. **默认 bin_mean**（唯一经 pilot 端到端验证的模式，E00a 回归必须用它）；
  3. E03 网格（阶段 2）对比三者：DS02 hold/test 滚动 AUC + FAR(first3) + CUSUM onset 行为，胜者写入正式配置并更新本 ADR；
  4. 若 linear 胜出，与 docx 表述自然对齐；若 bin_mean 胜出，论文方法章按 bin_mean 表述（docx 为思路说明，论文以实验定稿为准）。
- 影响：configs `q.detrend`；tests/test_qbaseline.py 锁定两模式行为；E03 issue。
