# E8 原方案严格复现 —— 固定协议（运行前冻结）

日期：2026-12-24。执行：runner（t2）。依据《实验任务总清单_联合模型与独立验证.md》E8 与统一协议§6。
本文件在发车前固定；运行后不得按结果更改结构、超参、阈值或报警规则。失败留证不补造。

## 1. 复现对象（论文原方案）

Chronos-2 编码器 + VAE + 工况 FiLM + 解码器，原始异常分数 = 重构误差。
架构与优化配方逐条对齐 `code/runs/ablation_main_20261217/PROTOCOL.md §1` 主配置
（runner `p0_ncm.py --exp finetune`，共享库 `ablation_lib.UnifiedHead`）：

- Chronos-2（/root/autodl-tmp/models/amazon/chronos-2，119,477,664 参数）全解冻微调；
  编码器内部 InstanceNorm 移除（IdentityNorm，与主线一致）。
- UnifiedHead：ns=5, dm=768, win=128, latent=64, cond_dim=4, dropout=0.2；
  full VAE（重参数化采样+KL，legacy use_vae=True）；
  full FiLM `z'=z*(1+γ(c))+δ(c)`，`nn.Linear(4,128)` PyTorch 默认初始化（非零初始化）；
  解码 `from_latent: Linear(64,5*768)` + `recon: Linear(768,128)`；head 840,320 参数（FiLM 支路 640）。
- 损失 MAE 重构（逐元素 L1 对(通道,时间)求和后批均值）+ β·KL，β=1e-3。
- AdamW：lr_enc=1e-3，lr_head=5e-3，WD=1e-3；BS=64；CosineAnnealingLR(T_max=EP)；
  编码器梯度裁剪 1.0，head 不裁剪；取最终轮权重（原方案无早停）。
- 种子 42/123/789；torch/numpy/random/cuda 全部设种。

## 2. 新协议适配（与 E1 完全相同的数据协议）

- 数据：dyn_1360226/{DS02,DS04,HPC,HPTLPT}.npz 的机组划分与健康窗（info 六列
  [split,unit,flight,healthy,severity,end_sec]）。训练=全部健康训练窗，验证=全部健康验证机组窗，
  测试=完整健康→退化过程。窗长 128s、判断间隔 60s、不跨航班（首窗末点偏移 127，stride 60）。
- 重构对象：5 个健康响应通道 [Wf,T50,T30,Ps30,Nf] 的 128s 测量序列 Yseq(N,5,128)，
  由 prep_yseq.py 按 dyn_1360226/prep.py 的逐位相同逻辑从源 h5 再生，
  并已验证再生 X/Y/info 与存储逐位一致、Yseq 端点==Y、全部有限。
- 工况向量 c = 4 条件通道 [alt,Mach,T2,TRA/N1_target] 窗内均值，训练集全局标准化（mw/sw）。
- 输入标准化：Yseq 用训练窗全局统计 mx/sx（float64，总体 std ddof=0 +1e-6，先划分后拟合，
  与 P1-A strict-stats 同口径），stats_sha256 入 config。
- 窗数：DS02 12569/3194/33258；DS04 17593/3716/59489；HPC 104625/28579/208043；
  HPTLPT 108523/29218/193327（train/val/test）。

## 3. 训练预算（唯一相对原主配置的数值适配，预先固定）

原主配置计算量 = 300ep × ceil(1715/64)=27 批 = **8100 优化步**（旧协议 DS02 小窗集）。
新协议全量健康窗下按族折算 EP=ceil(8100/ceil(n_train/64))，保持每 run 优化步数≈8100：
DS02 EP=42（8274步）、DS04 EP=30（8250步）、HPC EP=5（8175步）、HPTLPT EP=5（8480步）。
理由：E8 目的是隔离"结构/任务"与"评价协议"的贡献，训练计算量与原方案对齐；
若按字面 EP=300，HPC/HPTLPT 将达 ~45h/run（冒烟实测 0.329s/步），且训练量随数据集放大 60 倍，
反而破坏公平性。冒烟实测：BS64 峰值显存 6.35GiB（22GB 2080Ti 富余）。

## 4. 异常分数与残差接口（原始分数=重构误差）

- 主残差 e8（N_ev,5）：判断点（窗末点）逐通道重构残差，映射回 E1 归一化 Y 空间：
  e = (Yseq_std_end − recon_std_end)·sx/sy，与 E1 残差同空间同形状，
  joint_1224/measures.score 原样适用。
- 辅助 e8win（N_ev,5）：窗内平均绝对重构残差（同空间）。
- 辅助 e8orig（N_ev,）：原方案分数 = 逐元素平方误差时间均值→通道 max（标准化空间），
  评估时平铺为 5 通道使 robust/max 退化为该标量分数。

## 5. 评估协议（与 E1/age_1224 一致，measures.score 原样复用）

健康验证机组 P99（method='higher'）阈值；分数=逐通道 robust（减验证中位数/除验证 MAD）后通道 max；
连续三次越限且同航班合并为一次报警（事件起点计）；航班边界清零；
每百小时 6000 有效判断点折算误报事件；记录健康误差/大幅调节误差/低幅误差/初期 AUC/
误报率/退化后 10h、20h 检出、无误报及时检出（clean10/clean20）、首次报警时间。
汇总：先按种子对每机组平均，再按测试机组等权平均（evaljoint 口径）；另报三种子残差均值 ensemble。

## 6. 调度与证据

5×2080Ti 每卡一任务；e8_scheduler.py 队列锁 + e8_train.py 每 tag .claim 互斥；
启动前查输出存在且 SHA256 校验通过则跳过，禁重复启动。
每 run 保存：config.json（全参数+环境+窗数+机组+参数量+步数）、.log/.runlog（命令+日志）、
.pt（encoder+head 全权重）、.npy/.win.npy/.orig.npy（逐点残差）、.train.json（loss/kl 曲线+耗时）、
.sha256.json。阶段产物：precheck.json、env_snapshot.json、queue_state.json、progress.log、
failed_tasks.csv、e8_unit.csv、e8_methods.csv、e8_seeds.csv、e8_cost.csv。
发散判据：loss 非有限或 >1e6 → FAILED.json + exit 3，不静默重跑。
