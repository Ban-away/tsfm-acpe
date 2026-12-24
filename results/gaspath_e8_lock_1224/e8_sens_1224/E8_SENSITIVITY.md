# E8 基线 Steelman 敏感性 —— 预注册（运行前冻结）

日期：2026-12-24。执行：runner（t5）。captain 裁定(a)：主 E8 维持 8100 步+最终轮（原方案保真）。
本敏感性为合法 E8 开发集稳健性对照，填充空闲 GPU0/2/4，**不违反§4 HOLD，不启动独立子集**。

## 目的
证明"改进来自新任务/新结构，而非欠训的原方案基线"。给原方案 **3× 主 E8 计算量**，
检验其健康误差/早期检出是否仍显著劣于 E1 联合。若仍劣→强化结论；若追上→如实报告须重审。

## 设计（与主 E8 唯一差异=训练预算）
- 模型/配方/数据/评估与主 E8 **逐位一致**：Chronos-2 全微调 + UnifiedHead(full VAE+full FiLM 默认初始化+解码器)，
  MAE+KL1e-3，lr_enc1e-3/head5e-3 WD1e-3 BS64 cosine enc裁剪1.0 head不裁剪，最终轮权重；
  重构 5 健康响应通道 128s 序列，原始异常分数=重构误差；主残差=判断点逐通道重构残差映射回 E1 归一化 Y 空间。
- 数据复用主 E8 已制备 `/root/autodl-tmp/e8_1224/{f}.Yseq.npy` 与 `{f}.e8stats.npz`（同划分/健康窗/归一化，逐位一致）。
- 评估 `joint_1224/measures.score` 原样（P99 健康验证/连续三次同航班/航班清零/6000点/先种子后机组等权）。
- **训练预算=3×8100=24300 优化步**，EP=ceil(24300/ceil(n_train/64))：
  DS02 EP=124（24428步），DS04 EP=89（24475步）。种子 42/123/789。
- 范围：仅开发集 DS02/DS04 × 3 种子 = 6 run。GPU 物理 0-4（全 5 卡），每卡一任务。

## 与主 E8 关系
主 E8（e8_1224，8100步）证据完整保留，不删不覆盖。敏感性独立目录 `/root/autodl-tmp/e8_sens_1224`，
tag=`{f}.e8sens_{seed}`，每 run config/log/runlog/权重/逐点残差(.npy/.win/.orig)/train.json/sha256.json。
调度器 threading.Lock+新fd flock+每tag .claim 互斥+校验输出跳过禁重复。OMP/MKL/OPENBLAS=1+torch threads1。

## 对照与判据
三方对比（sens_comparison.csv）：E1 联合 both（joint_1224/final.csv）vs 主 E8（e8_1224/e8_methods.csv）
vs 敏感性 E8（sens_methods.csv），指标 err/dynerr/earlyauc/fp100/by10/by20/clean10。
"追上"判据（描述性，最终由 captain/auditor 裁定）：sens_err≤E1_err×1.10 且 sens_by10≥E1_by10。
E1 联合参考：DS02 err0.0069/by10 0.25/earlyauc0.637；DS04 err0.0078/by10 0.25/earlyauc0.495。

## 失败规则
发散(loss非有限或>1e6)→FAILED.json+exit3，不静默重跑；缺字段/中断留证不补造。
阶段产物：sens_env_snapshot.json/sens_queue_state.json/sens_progress.log/sens_failed_tasks.csv/
sens_methods/unit/seeds/cost/comparison.csv/SHA256SUMS.txt。
