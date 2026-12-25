# EXPERIMENTS 账本

> **铁律**：论文任何数字必须能沿 表→run_id→commit+config+数据CRC 链条回溯；不在本账本里的数字不得进论文。
> 行由 `python -m tsfm_acpe.run --ledger` 自动追加，或跑完手工补录（当日事当日毕——AutoDL 实例随时关机）。
> run_id 格式：`S<阶段>-E<实验号><变体>-<yyyymmdd>-<commit7>[-s<种子>]`。

| run_id | 日期 | commit | config | 数据CRC | 门结果 | 判定 | 产物 | issue |
|---|---|---|---|---|---|---|---|---|
| S0.9-PILOT-v4c-20261026-171d787 | 2026-10-26 | 171d787 | legacy/pilot/pilot_v3.py（v4c 参数内联） | DS02:e85c00fc | G5✓ G4✓ G3✓ G1✗ G2✗ | GO-with-conditions | 论文目录《Pilot验证报告.md》（数字存档；服务器日志随实例关机遗失） | - |
| MIN-S1-nuonly | 2026-10-28 | nogit | `configs/minimal_verify.yaml` | - | G1✓,G1b✗,G2✗,G3✓,G4✓,G5✓ | PARTIAL | `runs/minimal/MIN-S1-nuonly/metrics.json` | - |
| MIN-S2-m0-20261029 | 2026-10-29 | nogit | `configs/m0.yaml` | - | G1✗,G1b✗,G2✗,G3✓,G4✓,G5✓ | PARTIAL | `runs/MIN-S2-m0-20261029/metrics.json` | - |
| MIN-S2-m0-20261029 | 2026-10-29 | nogit | `configs/m0.yaml` | - | G1✗,G1b✗,G2✗,G3✓,G4✓,G5✓ | PARTIAL | `runs/MIN-S2-m0-20261029/metrics.json` | - |
| MIN-S3-m1a-20261029 | 2026-10-29 | nogit | `configs/m1.yaml` | - | G1✗,G1b✗,G2✗,G3✓,G4✓,G5✓ | PARTIAL | `runs/MIN-S3-m1a-20261029/metrics.json` | - |
| MIN-S3-m1a-fix-20261029 | 2026-10-29 | nogit | `configs/m1.yaml` | - | G1✗,G1b✗,G2✓,G3✗,G4✓,G5✓ | PARTIAL | `runs/MIN-S3-m1a-fix-20261029/metrics.json` | - |
| MIN-S2-m0-20261029 | 2026-10-29 | nogit | `configs/m0.yaml` | - | G1✗,G1b✗,G2✗,G3✓,G4✓,G5✓ | PARTIAL | `runs/MIN-S2-m0-20261029/metrics.json` | - |
| MIN-S4-M1-20261029 | 2026-10-29 | nogit | `configs/m1.yaml` | - | G1✗,G1b✗,G2✗,G3✓,G4✓,G5✓ | PARTIAL | `runs/MIN-S4-M1-20261029/metrics.json` | - |
| MIN-S4-M1-20261029 | 2026-10-29 | nogit | `configs/m1.yaml` | - | G1✗,G1b✗,G2✓,G3✗,G4✓,G5✓ | PARTIAL | `runs/MIN-S4-M1-20261029/metrics.json` | - |
| ARCHIVE-gaspath-e8-lock-1224-20261224 | 2026-12-24 | (本提交) | E8_PROTOCOL.md + frozen_protocol.json | SHA256SUMS: E8 141项冻结/全量184+归档件, joint 201项 | 六锁定条件形式满足; E2无达标优胜结构; age门控未满足 | HOLD-不放行 | results/gaspath_e8_lock_1224/ | labels 0/9 ready; t5 steelman补充待附记 |
| AUDIT-gaspath-data-audit-1224-20261224 | 2026-12-24 | (本提交) | t9判据audit_verdict.json | t8 SHA256SUMS 67/83逐位+14npz服务器端+2日志增长 | 完整性PASS; 早期检测充分性NOT_SUFFICIENT | NOT_RELEASED-早期检测/有条件-富通道基准 | results/gaspath_data_audit_1224/ | 独立HOLD不变; labels 0/9 |
| FINAL-gaspath-e8-lock-1224-路径A定稿-20261224 | 2026-12-24 | (本提交) | 路径A定稿routeA_final.json | t5 69项+t6 19项+e2 14项SHA256 | 六条件形式满足; 独立验证STOPPED; 早期检测降应用探索 | FINAL-路径A定稿 | results/gaspath_e8_lock_1224/ | 用户裁定停止54任务; labels 0/9 |
| FINAL-full-data-1224-20261225 | 2026-12-25 | (本提交) | 全数据定稿full_data_final.json | t10 82项(77OK+5偏差)+t11 87项+t8本地90项SHA256 | 主贡献=健康基准+动态校正+晚段检测; 早期data-inherent局限; t11授权应用探索 | FINAL-全数据定稿 | results/gaspath_e8_lock_1224/ | 早期正式独立验证STOPPED; LOCK_RELEASED未签发 |
| ARCHIVE-gemini-exp-1225-20261226 | 2026-12-26 | (本提交) | results/gemini_exp_1225/code快照+各阶段config_snapshot.json | 原始SHA256SUMS 6732条复核(e7 96/99逐跑全过+3汇总CSV t11跑后更新留痕)+再生10490条双端全过 | E0-E8全COMPLETE; gate1/gate2/3独立审计过; 诚信三门控全过; 冠军A4+B5+full_zero并列 | FINAL-Gemini套件定稿 | results/gemini_exp_1225/ | 大二进制npy/pt本地全量留存Gitee仅MANIFEST; e7六件套从144逐跑忠实重建(f50对账2.5e-16); 阴性如实(D比1.0205/X_v≈0.5/预训练非普适/E7精度门控未达) |
