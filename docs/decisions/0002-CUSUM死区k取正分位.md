# ADR-0002：CUSUM 死区 k 取早期分数正分位

- 状态：已采纳（2026-10-26）
- 背景：pilot v4c 用 k = 早期分数 75 分位，实测 k = −0.0102（detrend 后早期分数以负值与小正值为主，75 分位为负）→ 死区失效，g 自 cycle 2 起无阻力累积、立即触发。旧法 k = 0.5σ₀ 同样未对齐分数实际分布。
- 决定：
  1. k_mode = `percentile`，k 取早期分数的**正分位**（拟 90 分位，E00b 首测、阶段 3 标定 {85, 90, 95} 网格）；
  2. k ≤ 0 时**不静默修正**：如实输出 `k_nonpositive=true` 标志（`decision/cusum.py`），由调参轮定性；
  3. h = h_sigma·σ₀（网格 {4,5,6}），h₂ = h2_sigma·σ₀ 作故障级第二宣告阈（docx §三(三) 四级分级）。
- 影响：`decision/cusum.py` fit_params；configs `cusum.*`；E00b/E04。
- 备注：公式 g ← max(0, g + s − μ₀ − k) 同时减 μ₀ 与 k，detrend 后 μ₀≈0，死区≈k（docx §三(三) 已注明，不构成双重松弛）。
