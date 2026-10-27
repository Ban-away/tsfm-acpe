# EXPERIMENTS 账本

> **铁律**：论文任何数字必须能沿 表→run_id→commit+config+数据CRC 链条回溯；不在本账本里的数字不得进论文。
> 行由 `python -m tsfm_acpe.run --ledger` 自动追加，或跑完手工补录（当日事当日毕——AutoDL 实例随时关机）。
> run_id 格式：`S<阶段>-E<实验号><变体>-<yyyymmdd>-<commit7>[-s<种子>]`。

| run_id | 日期 | commit | config | 数据CRC | 门结果 | 判定 | 产物 | issue |
|---|---|---|---|---|---|---|---|---|
| S0.9-PILOT-v4c-20261026-171d787 | 2026-10-26 | 171d787 | legacy/pilot/pilot_v3.py（v4c 参数内联） | DS02:e85c00fc | G5✓ G4✓ G3✓ G1✗ G2✗ | GO-with-conditions | 论文目录《Pilot验证报告.md》（数字存档；服务器日志随实例关机遗失） | - |
