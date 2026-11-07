# tsfm-acpe · RC-TSFM

**时序大模型驱动的燃机运行异常状态检测**——冻结 Chronos-2 骨干上的三层最小适应（MetaRef 参考条件化 + LoRA 域适应 + RefGroup 健康参考组）+ V3 已验证决策机器（共形红线 + CUSUM + 四级分级），检测多源异构多工况燃机监控数据的运行异常。

> 方案：论文目录 `1-中期考核/方案设计/V4/RC-TSFM+完整方案汇报.md`（V5.2 终版）
> 实验：`V4/实验存档/RC-TSFM正式实验设计与执行手册.md`
> 证据：`V3/Pilot验证报告.md`（GO-with-conditions）｜ 代码正确性基准：`legacy/pilot/`（v4c 七轮验证）

---

## 方法概要

```
M1 = Chronos-2 基座（冻结）+ 三层最小适应：
  结构层 MetaRef    ν 参考条件化统计 → past-only 协变量（归一化免疫，ADR-0012 协变量模式默认）
  权重层 LoRA       Attn/FFN 低秩 r=8 delta（零初始化、可拔除）
  条件层 RefGroup   同机健康窗入组 + V/T/P/S/C 类型协变量（零手术）
  + 条件辅助头      REG 嵌入→下一窗 ν 预测（h_err 流，ADR-0011 条件启用）
分数流 z'(突发) + ν(渐变) + h_err(条件) → 逐流机内共形红线 → CUSUM(ν) → M窗N次 → 四级状态
```

## 目录结构

```
src/tsfm_acpe/
  data/           N-CMAPSS/C-MAPSS/Petrobras 适配器 + 标签单来源 + 窗口化 + 通道映射
  branches/       q_baseline.py（Q 支路）· l_forecast.py（L 支路 M0）· m1_model.py（M1 封装）
  calib/          conformal.py（机内共形双红线）
  decision/       cusum.py（k/h/h₂）· fusion.py（M窗N次+变点合流）· states.py（四级+归因）
  eval/           metrics.py（滚动/cycle AUC、FAR 前3周期、onset 分报）· evaluate.py（单入口）
  injection/      faults.py（spike/stuck/drift/gain 四类注入）
  training/       metaref.py（MetaRef 通道+LoRA+辅助头+斜坡课程）· t1_lite.py（训练循环）
  config.py       YAML→DotDict 深合并（m1 段）· run.py（全流程编排器）
configs/          base + m0 + nu_only + t1 + m1 + e00a/e00b/e03（实验矩阵 yaml）
scripts/          preflight · launch_remote · provision_server · verify_data · crc_audit ·
                  build_channel_map · weekly_digest · probe_reg · remote(rrun,up)
tests/            39 tests（合成全链路 + pilot 等价性 + 决策层 + M1 mock + 真实数据回归 + probe_reg）
legacy/pilot/     pilot v4c 冻结（E0 回归对照，勿改）
docs/decisions/   ADR 0001–0012（口径修正/CUSUM-k/差分否决/DS08d/detrend/MetaRef修复/实现路径）
results/          EXPERIMENTS.md 账本（论文数字唯一来源）
data_manifest/    crc_audit.json（10 个 h5 CRC-32 审计）
```

## 安装

```bash
pip install -e ".[dev]"          # 本地 CPU：全测试可跑
pip install -e ".[dev,l]"        # + chronos-forecasting + torch（L/M1 推理与训练需 GPU）
```

## 快速开始

```bash
# 本地测试（<15s，39/39 绿；无 GPU/权重可跑除 realdata+probe_reg 外全部）
pytest tests/test_smoke.py tests/test_m1.py tests/test_labels.py tests/test_qbaseline.py \
       tests/test_decision.py tests/test_injection.py tests/test_metaref.py \
       tests/test_probe_reg.py tests/test_realdata.py -q

# P0 REG 探针（本地源码确认，无需权重）
python scripts/probe_reg.py --source-only    # → confirmed: REG_INDEX=-2

# 服务器正式 run：
bash scripts/provision_server.sh                          # 一键环境（conda+依赖+权重+仓库）
bash scripts/verify_data.sh /root/autodl-tmp/data   # CRC 核验
bash scripts/preflight.sh HEAD configs/m0.yaml            # 强制核验（commit/参数/冒烟）
bash scripts/launch_remote.sh configs/m0.yaml S2-E0-$(date +%Y%m%d)
# 当日取回 runs/<run_id>/{report.md,metrics.json} → results/，账本加行
```

## 实验矩阵（V4 实验手册摘要）

| run | config | 训练 | 门/决策点 |
|---|---|---|---|
| E0 M0 基线 | `m0.yaml` | 否 | DP1 回归（ν vs pilot v4c ≤0.03） |
| E1 ν-only 对照 | `nu_only.yaml` | 否 | 特征注入基线 |
| E3 M1a | `m1.yaml -o m1.lora=false` | 否（零参） | DP2 辅助头开关 |
| E2b/E2 T1b/T1 训练 | `t1.yaml [-o m1.metaref=false]` | 是 | ckpt-b / ckpt-full |
| E6 M1 | `m1.yaml`（加载 ckpt-full） | 否 | DP3 G1+分支裁决 |
| E9 注入轴 | u20 4类×3强度×10位置×3种子 | 否 | G1 突发门≥70% |
| E10 G3 迁移 | FD001→FD004, Petrobras, 平台基线 | 否 | DP4 |
| E11 藏 W | KMeans 慢统计 vs 真 W | 否 | G2 |

**门**：G1 滚动 AUC≥0.7 且 ≥M0+0.05｜突发≥70%｜FAR≤α｜onset 3/3｜覆盖∈1−α±0.01
**分支裁决**：A(z'/h_err 增显著→三层主叙事) / B(ν 扛门→信息总线叙事) / C(delta≈0→砍层)｜全分支保底=ν+V3 决策机器

## 模型改进定位（消融八行）

M0 → ν-only（特征注入对照）→ M1a（MetaRef 结构）→ M1b（LoRA 权重）→ M1c（条件层）→ M1（总）→ M1−Ref → M1−aux。每行报 G1 全指标，delta≈0 的层砍除（裁剪纪律）。M1 相对 ν-only 的增益=分支裁决判据（区分"模型改进"与"特征注入"）。

## 算力与存储

- **GPU**：单卡 RTX 4090（24GB）足够（推理 ~1.5GB，训练 ~4–8GB；<40 GPU-h，~¥100）
- **存储**：50GB 数据盘（DS02 2.45GB + 权重 0.5GB + 缓存 2GB + 杂项）；100GB 若加载全部 9 个 N-CMAPSS
- **内存**：≥32GB

## 工作流（SOP 六步）

issue（假设/配置/预期门）→ 配置+代码走分支，本地 pytest 过 → 合并 main → 服务器 `checkout <hash>` → `preflight.sh` → `launch_remote.sh`（setsid 全脱离）→ 产物**当日取回**入 `results/` + 账本行（`--ledger`）→ 门不过写 ADR。

分支：`main`（稳定+tag）/`feature/*`；tag：`v0.0-pilot` … `v1.0-thesis`（过门才打）。

## 安全

仓库内不落任何凭据：Gitee 用 SSH key/凭据管理器（**token 不嵌 URL**）；AutoDL 走环境变量 `AUTODL_HOST/PORT/USER/PASS`（见 `scripts/remote/`）。

## 版本

| tag | 内容 |
|---|---|
| v0.0-pilot | Pilot v4c 七轮验证（GO-with-conditions） |
| main | S0 重构 + S2 M1 实现（covariate 模式 + LoRA + 辅助头 + probe_reg，39 tests green） |
| v1.0-thesis | （待冻结）全实验矩阵过门 + 论文表再生 |
