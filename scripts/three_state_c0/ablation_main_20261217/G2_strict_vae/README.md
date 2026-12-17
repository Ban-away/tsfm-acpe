# G2 严格变分组件消融

> 状态：**未开始训练**（t1 准备完成于 2026-12-17）。协议与检验族见上级 `PROTOCOL.md`（预注册，运行后不得更改）。

- 实验臂：deterministic(--vae-mode deterministic, z=μ,KL=0) / sample-noKL(--vae-mode sample_nokl, 采样,KL=0)；均 head_clip=false；full VAE 复用主配置
- 运行计划：新增 10 run（2臂×5种子）；GPU0 det / GPU1 samp-noKL；首种子42试跑合格后排队
- 检验族：F2: full vs det / full vs samp-noKL / det vs samp-noKL（paper5_full@max_P99, Holm3）
- 目录：configs / logs / checkpoints / raw_scores / per_seed / summary / figures（任务书 §11）。
- checkpoints 仅存 head 权重（~11MB/run）；编码器权重（477MB/run）默认不归档——磁盘约束，
  复现需按 configs 中 commit+seed 重训；此限制已写入 PROTOCOL §6。
- 复现命令模板（主配置公共参数见 PROTOCOL §1/§4）：
  `/root/miniconda3/bin/python /root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py --exp finetune --ep 300 --gpu <0|1> --seed <s> --tag <arm_s> --out-dir <本目录> <臂参数>`
- 代码分支：`ablation-main-20261217`；commit 见 PROTOCOL §7 回填记录。
