# 最小实验验证分支（experiment-minimal-verify）

**用途**：正式实验矩阵前的三步验证链，确认管道正确 + 拿到第一批真实数字 + 判断模型改进是否有信号。

## 三步验证

| 步 | run | 需 GPU | 门 | 过门含义 |
|---|---|---|---|---|
| ① ν-only | `configs/minimal_verify.yaml` | 否（CPU） | DP1：ν 滚动 AUC vs pilot v4c ≤0.03 | harness 正确，管道可信 |
| ② M0 基线 | `configs/m0.yaml` | 是 | 无门（记录基线） | z'/ν/s 真实数字（预期 z'≈0.49 盲区复现） |
| ③ M1a | `configs/m1.yaml -o m1.lora=false` | 是 | DP2：z' delta ≥+0.02 | 模型改进有信号→继续 T1 训练 |

## 执行（服务器）

```bash
# 步骤①（CPU，不需要权重）
python scripts/minimal_verify.py --h5 /root/autodl-tmp/data/N-CMAPSS_DS02-006.h5 --step 1

# 三步全跑（需 Chronos-2 权重 + GPU）
python scripts/minimal_verify.py \
  --h5 /root/autodl-tmp/data/N-CMAPSS_DS02-006.h5 \
  --model /root/autodl-tmp/pilot/weights/chronos-2 \
  --step all
```

输出：`runs/minimal/<run_id>/{metrics.json,report.md}` + `runs/minimal/summary.json`（三步门判定摘要）。

## Pilot v4c 参考数字（DP1 回归基准）

| unit | 滚动100后期 AUC |
|---|---|
| 11 | 0.720 |
| 14 | 0.756 |
| 15 | 0.602 |
| 20（holdout） | 0.598 |

## 分支策略

- 本分支与 `main` 并列，**仅用于验证**，验证通过后合并回 main 或直接在 main 上开正式实验。
- 验证结果（summary.json）归档至 `results/minimal_verify/`。
- 若 DP1 不过→停链排查（ν 计算路径 vs `legacy/pilot`）；DP2 无信号→走分支 B（ν 主导）或 DP2 预检。
