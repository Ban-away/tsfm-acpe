# gaspath-e8-lock-1224 归档交付（2026-12-24）

燃机气路退化检测后续实验：E1复核验证 + E8原方案严格复现 + E2公平比较汇总 + 方案决策与锁定条件评估。
团队 gaspath-e8-lock-1224；本目录由 integrator（t4）归档。完整本地归档（含大权重/残差）位于
`方案与实验/03_评审与修订/燃机退化研究路线论证_20261223/公开数据与模型设计/`；服务器证据 `/root/autodl-tmp/`（connect.nmb1.seetacloud.com:33261）。

## 决策结论

**独立验证 HOLD**：六条锁定条件形式均满足，但E2选择标准无达标优胜结构 + age预注册门控未满足 + labels前置0/9 ready。
不签发 LOCK_RELEASED，不放行54任务。详见 e2_decision_1224/方案决策文件_20261224.md 与 lock_conditions.json。

## 目录

- `joint_1224/` E1复核：final/final_unit + 冻结协议 + t1审计（72检查0失败）+ t4统计件 + 全量SHA256SUMS（权重仅清单）。
- `e8_1224/` E8复现：12run（4数据集×3种子）协议/指标/配置/日志 + 冻结SHA256SUMS(141) + 全量SHA256SUMS_FULL；.pt权重/.npy残差仅清单不上传。
- `e2_decision_1224/` E2比较+决策+锁定评估 + t4统计件。
- `reference_inputs/` E2重算所需小型参照（stage5/age/dyn权威字节）+ 溯源SHA256。
- `统计汇总与校验报告_20261224.md` 汇总口径、主指标、52项重算校验、双端SHA256、锁定状态。
- `实验任务总清单_联合模型与独立验证.md` 任务书（权威依据）。

## 复算

本地完整归档下运行 `python e2_decision_1224/e2_summary.py`（只读）可复现E2表；`python tools/t4_stats.py` 复现全部统计校验（51项）。
大文件（E8权重5.8GB/残差、joint权重、dyn npz）不上传Gitee，按SHA256清单向服务器或本地归档索取。

## 同步范围

轻量文本（py/csv/json/md/log/txt/runlog/claim/lock）。论文TeX不在本任务范围（Codex负责）。

## 校验注意

本目录 .gitattributes 设 `* -text`（禁CRLF转换）：SHA256SUMS 按 LF 原始字节计算，克隆后请直接校验，勿做行尾转换。

## t7 最终定稿（2026-12-24）

- 新增 `detection_appexplor_1224/`（t6 路径A固定协议检测应用探索：逐机组DS02/DS04+负对照+gate_passed=false+晚段正面结果）。
- 新增 `e8_sens_1224/`（t5 E8基线steelman 3×算力敏感性：6run+三方对比+独立核实；权重/残差仅MANIFEST）。
- `e2_decision_1224/` 增补 方案决策文件_路径A定稿_20261224.md + routeA_final.json：**独立验证STOPPED**，早期检测降为应用探索/案例分析，主贡献固定，七项主成果。
- 总清单见 `ARCHIVE_MANIFEST_FINAL_20261224.md`。

## t12 全数据阶段最终（2026-12-25）

- 新增 `gaspath_audit_features/`（t8全通道特征文本；npz 6.4GB服务器保留）、`multichannel_1224/`（t10多通道24run+X_s-only修订18run文本；权重/残差仅MANIFEST）、`indep_validation_1224/`（t11扩展验证54run文本；残差/权重仅MANIFEST）。
- `e2_decision_1224/` 增补 方案决策文件_全数据定稿_20261225.md + full_data_final.json：主贡献=健康基准建模+动态响应校正+晚段检测（c2 DS04零误报+.0068）；早期检测=诚实data-inherent局限；X_v泄漏裁定；题目保留检测贡献诚实定位。
- 总清单见 `ARCHIVE_MANIFEST_FULLDATA_20261225.md`。全阶段t1-t11 COMPLETE。
