# Gemini 方案改造与完整验证实验套件（2026-12-25）

> **论文题目**：《时序大模型驱动的燃机气路性能退化检测技术研究》  
> **目标**：打造一篇**创新点锐利、紧扣“时序大模型驱动”题目、物理机理扎实、全 14 子集（N-CMAPSS 9 子集 + AGTF30 5 变体）充分验证、且经得起盲审敲打**的高质量硕士学位论文实验体系。  
> **输出目录**：`D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\Gemini方案改造_20261225`

> **⚠️ 实测核验加注（t15 · 2026-12-26）**：本套件设计文档中「X_v 喘振裕度 AUC=1.0」「TRA 91.29%→23%」「亚 patch 第一直接败因」为**原始假设**，E0–E8 实测未复现/部分达成（X_v 逐通道 AUC≈0.5；TRA 误报 4/4 降但数值目标未达；D 比均值 1.0205）。结果以 results/README 与 gate1/gate23 验收报告实测值为准，论文不得携带三句强断言。

---

## 一、关于本地与服务器数据集位置的实核说明

经全盘核查（本地毕业论文目录、历史脚本 `dyn_1360226/prep.py`、`e8_1224/indep_prep.py`、`multichannel_1224/prep_sensors.py`、`gaspath_data_audit/数据完备性审计报告.md`）：

- **本地 Windows 目录未存放原始 `.h5` 文件**（仅存有归档的元数据、报告、指标 CSV、以及 `role_pilot_0040422/{DS02,DS04,HPC,HPTLPT}.json` 四份航班清单）。
- **全部 14 份完整 `.h5` 数据集位于实验服务器**：
  - N-CMAPSS（9 子集，共约 7,000 万行 / 115 万窗）：`/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_{DS01,DS02,DS03,DS04,DS05,DS06,DS07,DS08a,DS08c}*.h5`
  - AGTF30（5 变体，共约 2.05 亿行 / 337 万窗）：`/root/autodl-tmp/data/AGTF30/AGTF30_{HPC,HPT,HPTLPT,LPCHPC,ALL}.h5`
- **重要 Schema 差异已在代码中严格适配**：
  1. `W_var` 原始顺序均为 `[alt, Mach, TRA, T2]`，统一重排为 `[alt, Mach, T2, TRA]`；**AGTF30 中第 4 路必须替换为 `X_a[:, 10]`（`N1_target`）**。
  2. `X_s_var`（14 路物理传感器）：`[0:T24, 1:T30, 2:T48, 3:T50, 4:P15, 5:P2, 6:P21, 7:P24, 8:Ps30, 9:P40, 10:P50, 11:Nf, 12:Nc, 13:Wf]`；5 个目标健康响应索引 `[13, 3, 1, 8, 11]` = `[Wf, T50, T30, Ps30, Nf]`。
  3. **禁输入硬断言**：`X_v14`（AGTF30 上 `SmFan/SmLPC/SmHPC` 早期 AUC=1.0 属健康衍生泄漏，且 `W31/W32` 全 NaN）与 `T10`（退化真值修正量）在数据加载器中被代码级硬屏蔽，**仅可在 E0 泄漏对照演示中显式开启验证**。
  4. 本套件自带 `src/data/build_labels.py`，逐位对齐 `role_pilot_0040422/DS04.json` 语义，可自动为全部 **14 子集（含此前未纳入 `t11` 的 `DS07`）** 生成航班级清单。

---

## 二、目录结构

```text
Gemini方案改造_20261225/
├── README.md                              # 本文件
├── 01_总体方案与实验设计.md                # 论文定位、旧/新/融合分析、q失败五大根因、E0-E8 全量实验矩阵与止损判据
├── 02_物理引导注意力与模型结构改造详解.md   # 燃机物理第一性原理 → A/B/C/D/E/F 六大结构改造数学公式与实现设计
├── 03_适用时序大模型选型与下载清单.md       # 8 款 TSFM（含 FlowState/TiRex-2/Chronos-2/Moirai-2/Sundial 等）选型与下载命令
├── 04_运行手册与验收清单.md                # 分阶段执行顺序、5×2080Ti 多卡调度、断点续跑与统计验收标准
├── configs/
│   ├── datasets.yaml                      # 14 子集完整路径、通道索引、气路站位 DAG、冻结划分
│   └── experiments.yaml                   # E0-E8 全部实验臂超参、种子、少样本比例、误报预算
├── src/
│   ├── data/                              # schema / 自动标签构建 / 全量窗口+亚patch+非对称特征 / Dataset+ICL记忆库
│   ├── models/                            # 公平基线 / 8款TSFM统一适配器 / 方案A物理注意力 / 方案B LPV-SSM / 方案C气路图 / 方案B+A+D主模型 / 方案E蒸馏 / 方案F ICL
│   ├── losses/                            # 条件隔离异方差 Laplace NLL / 分位损失 / 反事实正交 / HSIC 机龄去混淆 / 热力一致性
│   ├── eval/                              # 双口径评估（冻结128s+论文50/50）/ 因果趋势检测器(CMA/EWMA/CUSUM) / 机龄负对照与TRA极差审计
│   └── utils/                             # 复现工具、线程+进程双锁调度、机组级配对检验与Holm校正
├── scripts/
│   ├── 00_check_env_and_data.py           # 环境、包、权重、14 子集 Schema/完整性预检
│   ├── 01_prepare_all_data.py             # 全 14 子集构建 labels + windows + static + D + du+/du- + X_s14
│   ├── 02_run_e0_repro_and_baselines.py   # E0：公平基线对照 + X_v泄漏警示 + 亚patch消融
│   ├── 03_run_e1_attention_physics.py     # E1：方案 A 注意力物理改造全因子消融
│   ├── 04_run_e2_slow_fast_ssm.py         # E2：方案 B 快慢双流 LPV-SSM + TSFM 超网络（主推架构）
│   ├── 05_run_e3_gaspath_graph.py         # E3：方案 C 气路站位因果图注意力 + 部件定位
│   ├── 06_run_e4_hetero_and_trend.py      # E4：方案 D 条件异方差包络 + 因果趋势检测闭环 + 去混淆正则
│   ├── 07_run_e5_tsfm_zoo_and_fewshot.py  # E5：8 款 TSFM 跨基座 + 少样本/冷启动数据效率曲线
│   ├── 08_run_e6_icl_and_transfer.py      # E6：方案 F In-Context 健康记忆检索 + 跨子集/跨机型迁移
│   ├── 09_run_e7_distillation.py          # E7：方案 E TSFM→轻量 LPV-SSM 物理蒸馏 + 延迟/显存基准
│   ├── 10_run_full_14subset_and_stats.py  # E8：全 14 子集正式汇总、统一统计检验、LaTeX 表导出
│   └── run_queue.py                       # 多卡并发队列（修复原 fcntl 线程不互斥 bug）
└── tests/
    └── test_smoke_synthetic.py            # 纯 CPU 合成数据冒烟测试（无需 .h5 与大模型权重）
```

---

## 三、快速验证顺序（先在本地测通代码，再上服务器跑）

1. **本地 CPU 冒烟测试（无需 `.h5` 与下载模型）**：
   ```bash
   python tests/test_smoke_synthetic.py
   ```
2. **服务器环境与 14 子集数据预检**：
   ```bash
   python scripts/00_check_env_and_data.py --data-root /root/autodl-tmp/data --models-root /root/autodl-tmp/models
   ```
3. **全 14 子集统一数据预处理（双精度统计、无泄漏、支持断点续跑）**：
   ```bash
   python scripts/01_prepare_all_data.py --datasets ALL14 --data-root /root/autodl-tmp/data --out-root /root/autodl-tmp/gemini_exp_1225
   ```
4. **先跑 3–5 天 MVP（DS02 + DS04 + HPC + HPTLPT）过门控，再扩至全部 14 子集**：详情见 [04_运行手册与验收清单.md](04_运行手册与验收清单.md)。

---

## 四、三条不可妥协的科研诚信准则

1. **严禁泄漏**：`X_v`、`T`、`hs`、`elapsed`、`RUL` 绝不进入检测模型输入；异方差头 $\hat{\sigma}(c,\dot{c},R_a)$ **绝不接收实测响应 $y$**；阈值与趋势检测器超参/阈值**仅由健康验证机组确定**。
2. **严禁以机龄伪装退化**：所有实验统一随附 `time-only`、`flight-only` 与扣除 `age/age²/cycle/cycle²` 的偏 Spearman 负对照。
3. **严禁只打软靶子**：新主推架构必须同时打过 **同输入交互回归 / Lag-MLP / TCN / CNN-AE / 原方案字面口径 `E8-Orig` / 随机初始化同结构骨干 / `stage5 full-zero`**，并用**机组级配对检验 + Holm 校正**报告胜/平/负。
