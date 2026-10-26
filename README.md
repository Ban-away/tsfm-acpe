# TSFM-ACPE

时序大模型驱动的燃机运行异常状态检测 —— 实验代码库（私有）。

## 结构
- `pilot_run.py`：阶段 0.5 端到端 Pilot 验证（Go/No-Go 五门），M0 零样本配置
- `tools/rrun.py`：AutoDL 远程执行助手（密码经环境变量 AUTODL_PASS 注入）
- `tools/up.py`：SFTP 上传助手

## 运行（服务器）
```bash
python pilot_run.py --smoke --h5 /root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5 \
  --model /root/autodl-tmp/pilot/weights/chronos-2 --out /root/autodl-tmp/pilot/out_smoke
python pilot_run.py        --h5 ... --model ... --out /root/autodl-tmp/pilot/out
```

## 文档（不入库，单源真相在本地论文目录）
- 方案：`1-中期考核\方案设计\V3\燃机异常检测论文最优方案设计.md`（V3.5）
- 手册：`...\实验设计与执行指导手册.md`
- 思路：`...\TSFM-ACPE方案基本思路.md`、`...\向导师汇报_方案基本思路.md`

## 数据完整性
N-CMAPSS 全 10 文件与官方发布包 CRC-32 逐字节一致（审计表见本地 `data\N-CMAPSS\crc_audit.json`）；
DS08d 官方自损 32B，永久排除。
