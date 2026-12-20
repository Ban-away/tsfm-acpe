# P1-A 预注册统计族与协议冻结（2026-12-19，查看结果前登记）

> 依据：总方案 §3.4。本文件在 P1-A 任何结果产出前固定；运行后不得更改检验族/指标/排除规则。

## 协议冻结

- **统计量**：先划分再拟合；仅 1715 训练窗的 102900 原始采样点；逐通道 float64 累加；总体 std（ddof=0）+1e-6；
  冻结 mx/sx（传感，缩减轴 window×time）与 mw/sw（工况 4 维窗均值，缩减轴 window）；
  记录通道次序/输入类型/缩减轴/stats_sha256；训练/验证/测试同一变换。`--strict-stats` 实现，哈希入 config。
- **臂**：full（Chronos-2 全量微调，入口恒等，L64，4 维工况→64 γ/δ，采样后 (1+γ)⊙z+δ）；
  no-mod（同编码器重构头，调制旁路，解码输入 z，`--no-film`）；
  CNN-AE（cnn_ae_fair 网络：Conv1d 14→32→16 enc / 16→32→14 dec，kernel3 pad1 ReLU，约 2.4 万参数，
  EP300/BS64/AdamW lr1e-3 wd1e-3/cosine，早停 patience30 每 10ep 查 427 健康验证 L1，恢复最优；L1 损失）；
  传统参照 MAD/PCA/KNN/LOF/OLS 各一套固定配置（确定性各计一次）：
  - MAD：逐通道训练点 median/MAD，窗均值 robust z 取通道 max；
  - PCA：840 维标准化展平窗，n_components=10，重构 MSE 取通道 max；
  - KNN：840 维，k=5，到训练窗均距；
  - LOF：840 维，n_neighbors=20，novelty，-negative_outlier_factor；
  - OLS：逐通道对逐点工况（4 维+截距）回归（102900 训练点拟合），窗均残差平方取通道 max。
- **种子**：42/123/456/789/2024；正式训练不依测试表现换种子。
- **Chronos 训练**：BS64/300ep/AdamW/cosine/WD0.001/encLR0.001/headLR0.005/仅编码器 clip1.0/MAE 14×60 求和批均值/KL0.001；
  记录初始化/数据顺序/RNG 状态/推理采样次数（=1，重参数化单次采样，不得以后验均值替代）。
- **评价**：p1a_eval.py 共同模块；max 聚合；自身健康验证 P99（linear 插值，严格>）；
  混淆矩阵/prec/rec/F1/FPR/实际阈值；全段/早段(删晚段)/晚段(健康+早段为负) AUC + 全段 AP；
  composite5=mean(prec,F1,1−FPR,AP_full,AUC_late)；NA 注明分母；逐机组+机组等权+合并；1%/5% FPR 检出率；
  测试 ROC 工作点不反用部署阈值。
- **保存**：全量权重 encoder+head + 标准化参数 mx/sx/mw/sw + 阈值（`--p1a` 强制 full ckpt）。

## 检验族（预注册）

- **P1A-F**（主族，2 项，Holm 族内校正）：
  1. full vs no-mod
  2. full vs CNN-AE
  - 主指标：composite5（五项综合分）@ 自身验证 P99。
  - 共同收敛种子逐对差值、样本 std、均值差及 95% CI（t 分布）；双侧配对 t；同列精确符号检验（小样本限制）。
  - 少于两对不估 std/t；发散保留日志不用零分；窗口序列相关不视作独立重复（统计单位=种子）。
- 传统参照（MAD/PCA/KNN/LOF/OLS）：确定性单次，描述性对比（无种子配对，不入 P1A-F）。
- 若两模型随机源无法有意义配对，另列非配对敏感性（Welch），注明。

## 排除与失败规则

- 发散（loss 非有限或 >1e6）：FAILED.json+日志保留，listwise 剔除显式 n；臂 ≥2 发散降级描述性。
- 缺字段/中断：记录原因，不补造。
