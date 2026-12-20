# 检查点归档政策（2026-12-18 captain 决策，git 记录）

## 决策（选项 b）

1. **G6 已完成 26 run**：保留 head-only 归档 + 重训复现说明。config 含 commit+seed+标准化参数（mx/sx/mw/sw）+阈值，可重训复现；
   论文注明："检测头归档+编码器可经 config/seed 重训复现，非逐位权重存档"。**不为存档权重单独重训 26 run**（省 26 GPU 时，结果科学有效已验证）。
2. **G6 剩余 14 run 及所有新任务**（P1-A/t13、P1-B/t15、t16 匹配删窗、t17 LOO 重训部分、t18 逐点隔离）：
   一律 `--save-ckpt full`（encoder 477MB + head + 标准化参数 + 阈值）；滚动归档校验后删服务器防爆盘。
   执行细节：政策生效时 interp scale s456/789/2024 与 extrap scale s2024 共 4 run 已在跑（队列脚本已解析，续 head-only，
   与已完成 26 run 同政策）；shift 臂 10 run 起自动 full。即 G6 共 30 run head-only + 10 run full。
3. **可选待办（当前不做）**：若后续审稿明确要求 G6 逐位全量权重，再单独补重训 26 run。
   runner 评估（2026-12-18，captain 授权评估）：**不值得主动补重训**——26 GPU 时仅换存档完整性，科学结论已验证有效，
   head-only+config/seed 重训复现说明已可接受；维持可选待办，审稿要求时再执行。
4. 本地 D 盘 281GB 充足，全量 ckpt 归档本地（`主配置消融_20261217/<组>/checkpoints/`）。

## 外部数据政策（2026-12-18 captain 变更）

- **t19 AGTF30 / t20 Figshare 由用户自行下载，runner 不执行任何 wget/curl/zenodo 下载**。
- 已启动的 AGTF30 下载已立即停止（进程清零、部分文件删除）；仅保留 Zenodo 记录元数据文档
  （README/MANIFEST_v1.1/SHA256SUMS_v1.1/NOTICE/LICENSE，服务器 /root/agtf30/）供数据就位后核验用。
- t19/t20 流程：等用户提供已下载数据路径 → 核标签（hs/故障起点/寿命终止）+ 通道物理对齐 + 发布方划分核验 → 再训练。
- AGTF30 关键核验值（Zenodo records/24294565，v1.1）：AGTF30_HPTLPT.h5 size=12387561399，md5=35f1e7f980afe50eb238fbadae474f3a。
- §5.3 Gas Turbine Lifetime 跳过（captain 指令）。

## 执行机制

- `g6_arm_queue.sh` 已含 `--save-ckpt full`（后续臂批次自动生效）。
- `roll_archive.py` 支持 `{tag}.encoder.pt`：SFTP 取回→字节数校验→删服务器件；manifest 跟踪 ckpt_deleted。
- 服务器磁盘警戒：空闲 <2GB 时暂停新 run 排队（人工介入）；当前滚动清理稳态占用 ~1GB  transient。

## 复现说明（论文表注用）

> 检测头权重逐 run 归档；全解冻微调的编码器权重自 G6 剩余 run 与新任务起全量归档。
> 早期 26 run 的编码器可经 config（commit、seed、标准化参数、阈值）重训复现，非逐位权重存档。
