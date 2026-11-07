# 数据来源与完整性策略（大文件不入库，凭 CRC 可重建）

Gitee 限制：单文件 100MB、仓库建议 <500MB → **h5/权重/窗缓存永不入 git**。
入库的只有：本说明、`crc_audit.py`、CRC 清单（`data_manifest/crc_audit.json`，若已提交）。

## N-CMAPSS（方法研发主数据）

- 来源：NASA PCoE "Turbofan Engine Degradation Simulation Data Set 2"（N-CMAPSS），
  官方 zip：`17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip`
- 10 个 h5：DS01-005 / DS02-006 / DS03-012 / DS04 / DS05 / DS06 / DS07 / DS08a-009 / DS08c-008 / DS08d-010
- **DS08d-010.h5 官方包自损**（zip 成员比其 HDF5 超级块 stored_eof 短 32B）→ 永久排除（ADR-0004），
  DS08 家族以 08a/08c 为准。
- 完整性：本地全 10 文件 CRC-32 与官方 zip 逐字节一致，审计记录
  `D:\Development\paper\data\N-CMAPSS\crc_audit.json` + `ds08d_restore_log.md`（论文目录，不入 git）。
- 服务器核验：上传后 `bash scripts/verify_data.sh /root/autodl-tmp/data`。

## C-MAPSS FD001–004（文献对标 + 跨工况）

- 来源：NASA PCoE "Turbofan Engine Degradation Simulation Data Set"（原始 C-MAPSS）。
- 文件：train/test/RUL_FD001–004.txt（本地 `D:\Development\paper\data\C-MAPSS\`，体量小，仍不入库）。

## Petrobras（真实工业燃机）

- 来源：Petrobras 公开燃机监控数据集（单 CSV，81 列 = role + offset_seconds + 79 测点）。
- 三段 role 时间不连续 → 三段独立口径、严禁跨段窗（手册 §1.3）。

## PHM2024/2025（增量）

- 来源：PHM Society Data Challenge；zip CRC 已验（记录在案）。

## Chronos-2 权重

- `amazon/chronos-2`（HuggingFace，Apache-2.0）；国内镜像 `HF_ENDPOINT=https://hf-mirror.com`。
- 服务器缓存 `/root/autodl-tmp/pilot/weights/chronos-2`（provision_server.sh 自动拉取）。
