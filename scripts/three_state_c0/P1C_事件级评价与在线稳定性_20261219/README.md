# P1-C 事件级评价与在线稳定性（2026-12-19，原G7合并）

总方案§3.6。CPU事件回放复用P1-A独立分数（v2核定标签）；在线基准CPU版（t16占GPU），GPU版脚本交runner。

## 核心结论

- 事件机制k=3确认/≤阈值重置/分段不串接/跨onset另列，与复核audit.py语义4/4机组一致。
- **全局P99下无臂满足误报预算≤1次/100健康h**：full 39.1/no 31.4/CNN-AE 67.9/传统6.4–107；全部4机组检出，延迟full 3.85h/no 2.58h/CNN-AE 1.49h。no-mod FA低于full（调制增排序也增健康越限）。
- 逐机组前300确认健康窗P99：full FA 0–0.51/100h达预算，但延迟33–90h且1/4机组漏检。
- 分层阈值（KMeans-6仅健康训练验证定层，<30回退）FA反升（阴性保留）；预算匹配oracle阈值=P99×6–12（回顾上界，0 FA，延迟6–12h）。
- CPU在线基准：单窗83.1ms中位/90.0ms P95，11.9窗/s，RSS峰1.97GB，无长期增长，断点恢复分数逐位一致，异常0。
- 固定流vs离线：corr 0.9999997、越限一致99.875%（RNG处理注明，单次采样未用后验均值替代）。
- 审计发现：encoder ckpt按前缀过滤漏13键（shared/input/output_patch_embedding）→已修复加断言重跑。
- 受控漂移（预注册T24+3σ阶跃行30120起）：注入后3窗确认持续越限，分数~3000×、越限100% vs 9.4%；受控≠自然。

## 文件

- `P1C_报告_2026-12-19.md` — 主报告
- `p1c_protocol.json`（预注册）、`events.csv`（14663）、`per_unit_metrics.csv`（304）、`uncalibratable.csv`（0）、`summary.json`、`logic_validation.json`
- `online/` — online_benchmark_cpu.json、stream_scores.npz、benchmark_cpu.log
- `scripts/` — p1c_event_replay.py、p1c_online_benchmark.py、p1c_online_benchmark_gpu.py（GPU交runner）

## 服务器

`/root/autodl-tmp/code/runs/ablation_main_20261217/P1C_event_online/`；GPU脚本`scripts/three_state_c0/p1c_online_benchmark_gpu.py`（CUDA_VISIBLE_DEVICES=<空闲卡>运行）。

## 移交

runner：GPU间隙跑GPU基准（协议相同含显存峰值）。integrator：事件/在线/漂移表用本目录CSV/JSON；在线主张GPU完成前限CPU参考；FA预算阴性结果如实写入。