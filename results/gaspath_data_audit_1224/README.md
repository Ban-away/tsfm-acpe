# gaspath_data_audit_1224（t9 气路数据完备性+检测充分性审计）

2026-12-24，integrator（团队 gaspath-e8-lock-1224，t9）。CPU审计，只读t8证据，不训模型不调参。

## 判定（诚实）

- 数据完整性 **PASS**：全部适用通道 nan/inf=0；AGTF30 W31/W32结构性不适用、T健康参数53行结构性恒零（故障模式特异性），均非缺失；独立抽查DS02/DS04/HPC与t8差0.0。
- 早期退化检测信息充分性 **NOT_SUFFICIENT**：可容许通道（W4工况+X_s14物理传感器）在全部14子集早期AUC<0.60（近随机）；AGTF30 X_v14=1.0为健康衍生虚拟量（喘振裕度）标签泄漏式循环，不可作独立早期检测证据。
- 放行：以早期检测为目标的多通道实验 **NOT_RELEASED**；富通道健康基准/动态响应建模 **有条件放行**（X_v/T禁输入，不宣称早期检测，冻结评估协议不变，新预注册臂以冻结E1为参照）。
- 独立验证 **HOLD 不变**。

## 内容

- 数据完备性审计报告.md：完整报告（完整性/充分性/可行性/通道选择/实验设计/放行）。
- audit_verdict.json：机器可读判定（criteria/evidence/release_decision/honest_verdict）。
- channel_adequacy.csv（588行，=unit_metrics.csv）：逐通道×子集完整性/可容许性/退化信号/机龄混淆/早期可分/建议。
- subset_summary.csv（14行，=metrics.csv）：逐子集完整性+可容许最佳早期AUC+判定。
- t8_source/：t8证据文本副本（channel_features/combinations/key_findings/14子集meta/SHA256SUMS/脚本/日志）；features.npz 6.4GB保留服务器仅清单。
- t9_spotcheck.json + t8_server_sha_check.txt：独立抽查与服务器端清单核验。
- t9_audit.py / t9_report.py / t9_explore.py / t9_spotcheck.py：审计工具链。
- progress.log / failed_tasks.csv（空）/ config_snapshot.json / SHA256SUMS.txt。

## 校验

.gitattributes 设 `* -text`（禁CRLF转换）；SHA256SUMS按LF原始字节。复算：`python t9_audit.py && python t9_report.py`（需t8_source与joint_1224/final.csv在本地归档）。
