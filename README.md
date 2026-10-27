# tsfm-acpe

时序大模型驱动的燃机运行异常状态检测（TSFM-ACPE）——冻结 Chronos-2 局部预测（L 支路）+ 同机纵向基线（Q 支路）+ 机内共形红线 + CUSUM 变点双判据 + 四级状态分级。

方法基准：论文目录《研究思路说明.docx》（最终提交版）§三；执行基准：《正式实验执行计划.md》+《实验设计与执行指导手册.md》；可行性证据：《Pilot验证报告.md》（GO-with-conditions）。

## 目录结构

```
src/tsfm_acpe/        正式代码包（data 装载/标签/窗口 · branches Q/L 支路 · calib 共形 ·
                      decision CUSUM/合流/四级 · eval 指标单入口 · injection 四类注入 · run 编排器）
configs/              实验配置（base + E00a 回归 + E00b 新口径首测 + E03 示例；常数零硬编码）
scripts/              crc_audit / build_channel_map / preflight / launch_remote / provision_server /
                      verify_data / weekly_digest / remote(rrun,up 凭据走环境变量)
tests/                pytest：合成数据全链路冒烟 + pilot 等价性锁定 + 决策层单测 + 真实数据回归(realdata)
legacy/pilot/         pilot 七轮代码冻结存档（E00a 回归对照，勿改）
docs/decisions/       ADR 决策记录（口径修正、CUSUM k、差分否决、DS08d 排除、detrend 方案）
results/              EXPERIMENTS.md 账本（论文数字唯一来源）+ 每 run 的 report/metrics
data_manifest/        CRC-32 数据审计清单（大文件本体永不入库，见 scripts/DATA_SOURCES.md）
```

## 快速开始

```bash
pip install -e ".[dev]"          # 本地（CPU 可跑全部测试；L 支路需 [l] + GPU）
pytest tests -q                  # 冒烟 + 等价性 + 决策层单测（合成数据，<2 分钟）
pytest tests -m realdata -q      # 真实数据回归（需本地数据，缺文件自动 skip）

# 正式 run（服务器）：
bash scripts/preflight.sh HEAD configs/e00b_corrected.yaml     # 强制核验（commit/参数/冒烟）
bash scripts/launch_remote.sh configs/e00b_corrected.yaml S1-E00b-$(date +%Y%m%d) --skip-l
# 跑完当日：取回 runs/<run_id>/{report.md,metrics.json} → results/<run_id>/，账本加行，关 issue
```

## 工作流（执行计划 §四 SOP）

1. 开 issue（假设/配置/预期门，一轮一变量）→ 2. 配置+代码走分支，本地 pytest 过 → 合并 main →
3. 服务器 `git fetch && git checkout <hash>` → 4. `preflight.sh` → `launch_remote.sh`（setsid 全脱离）→
5. 产物**当日取回**入 `results/` + 账本行（`--ledger` 自动追加）→ 6. 门不过写 ADR。

分支：`main`（稳定+tag）/`dev`/`feature/*`；tag：v0.0-pilot … v1.0-thesis（过门才打）；
Release 说明 = 门摘要 + 账本区间 + 复现命令。

## 安全

仓库内不落任何凭据：Gitee 用 SSH key/凭据管理器（**token 不嵌 URL**）；AutoDL 走环境变量
（`AUTODL_HOST/PORT/USER/PASS`，见 scripts/remote/）。
