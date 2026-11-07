# legacy/pilot —— Pilot 七轮代码冻结存档（勿改）

pilot 阶段（2026-10-25/26，七轮 v1→v4c）的原始代码，**原样冻结**：
结论与数字以论文目录《Pilot验证报告.md》为准；本目录仅作 E00a 回归对照与历史追溯。

| 文件 | 轮次 | 说明 |
|---|---|---|
| pilot_run.py | v1 | 仅 L 支路（Chronos-2 惊异分）+ 共享工具（load_unit/batch_predict/score_rows/window_agg/p0_labels），被 v2/v3 import |
| pilot_v2.py | v2 | 训练路线尝试（TRAIN={2,5,10} 上训练小模型）——路线放弃，仅存档 |
| pilot_v3.py | v3→v4c | Q 支路同机纵向基线 + detrend + 机内校准 + 五门；v4c 为最终形态（k=75th 失效参数保留原样） |

在目录内直接运行（pilot_v3 import pilot_run，需同目录）：

```bash
python pilot_v3.py --h5 <DS02.h5> --model <chronos-2路径> --out <目录> --stride 60
```

已知问题（保留原样不修）：v4c 的 CUSUM k=75 分位在 detrend 后为负（ADR-0002）；
评估口径为旧口径（ADR-0001）。正式实现见 `src/tsfm_acpe/`（等价性由 tests/test_qbaseline.py::test_pilot_equivalence 锁定）。
