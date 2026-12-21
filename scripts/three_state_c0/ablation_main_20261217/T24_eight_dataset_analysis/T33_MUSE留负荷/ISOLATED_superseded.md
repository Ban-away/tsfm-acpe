# 隔离标记：T33旧预检作废（superseded）

> 2026-12-21 Codex调度：禁假设绝压直接换算，旧结果隔离。

本目录下列早期产物**作废隔离**，因继承t20_score.py无效单位假设（MUSE仿真P2/T2/T3/T4被当绝对Kpa/℃换算，实为CF Δ偏差/TE-CFTE负偏差/TF-CFTF归一化量）：

- t33_leave_load_out.csv（70折，复用旧12份npz）
- t33_summary.json
- T33_预检报告_20261221.md
- scripts/t33_leave_load_out.py（复用旧npz的预检脚本）
- T33_预注册_20261221.md（基于旧映射的预注册，待字典证实后重订）

**有效产物**：t33_raw_data_dictionary.json + scripts/t33_raw_data_dictionary.py + T33_数据字典判定_20261221.md（判定：未证实→止于审计）。

旧T20产物（主配置消融_20261217/T20_MUSE/12份npz+per_seed+summary） likewise 隔离，不得用于正式结论。暂不放行GPU及旧映射推理。详见T33_数据字典判定_20261221.md。