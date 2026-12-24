# 归档总清单 · 全数据阶段最终（ARCHIVE_MANIFEST_FULLDATA，t12，2026-12-25）

gaspath-e8-lock-1224 全阶段（t1-t11）最终归档清单。前序清单（ARCHIVE_MANIFEST_20261224.md / ARCHIVE_MANIFEST_FINAL_20261224.md）为历史版本保留。
本地归档根：方案与实验/03_评审与修订/燃机退化研究路线论证_20261223/公开数据与模型设计/。服务器证据 /root/autodl-tmp/ 原样保留。

## 最终决策（全数据定稿）

- 主贡献=运行条件引导健康基准建模+动态响应校正+晚段（已建立退化）检测：c2多通道DS04零误报+dynerr.006847优于E1.009063；晚段AUC0.91-0.98全面优于原方案；9独立子集c2 dynerr低6-22倍、晚段+.05-.13。
- 早期检测=诚实data-inherent局限（特征级+模型级近随机+机龄混淆未解+3×算力确证结构优势）；AGTF30 X_v健康衍生泄漏裁定维持；题目保留检测贡献诚实定位。
- 早期检测标的正式独立验证STOPPED（t7用户裁定）；t11扩展=用户明确授权应用探索/全面表征（非早期检测验证）；LOCK_RELEASED未签发。
- 定稿：e2_decision_1224/方案决策文件_全数据定稿_20261225.md + full_data_final.json。

## 全阶段清单与SHA256

| 阶段 | 目录 | 清单 | 清单SHA256 |
|---|---|---|---|
| E1复核(t1) | joint_1224/ | SHA256SUMS.txt(222) | 2172d0669b9d6ad2dcad237624dfa3800df32d0aa19a9299b28d4d03cec5f496 |
| E8复现(t2) | e8_1224/ | SHA256SUMS.txt(141冻结) | f386a4763b0e738d1b72163e1d876486c3d03ecefa70d15d0748ff8084e2edbd |
| E8复现全量 | e8_1224/ | SHA256SUMS_FULL.txt | f199dc1cdafe7fefdb952380e842aedc52c2787568cc79a5806d2b4823c7b0ec |
| E2决策(t3/t7/t12) | e2_decision_1224/ | SHA256SUMS.txt | 7ae0c473d14a824f357209ad641616fa87e3ca9be7009d57a93d8b90a205f521 |
| E8敏感性(t5) | e8_sens_1224/ | SHA256SUMS.txt(69冻结) | 56c4396696118147d6719add562ccfa3223e235d295f62d85f9a0c25b1d44352 |
| E8敏感性全量 | e8_sens_1224/ | SHA256SUMS_FULL.txt | 434efd3e2b2c753a9fd5f18063e3180639c1795fc45170b227478cd7fc1f7b69 |
| 检测应用探索(t6) | detection_appexplor_1224/ | SHA256SUMS.txt(19) | e886f20825670dd80e51f4bac1c326cf74405063409a904610e94a893e76fe65 |
| 全通道特征(t8) | gaspath_audit_features/ | SHA256SUMS.txt(本地90)+server_frozen(83) | b033a80dd65af5ce8182675967c45bbcd5967ae362fd11668773779992bf33c6 |
| 数据审计(t9) | gaspath_data_audit/ | SHA256SUMS.txt(99) | 0832f0a3162cf06fb0fdb594bc3d94d35839defd0478b7e9701f82d969d4415a |
| 多通道(t10) | multichannel_1224/ | SHA256SUMS.txt(82冻结,77OK+5偏差留痕)+FULL(286) | ddd38613ced67a39e780cf6f753abba9644fb72137465dcf4cc9fcfadf460a9a |
| 扩展验证(t11) | indep_validation_1224/ | SHA256SUMS.txt(87)+FULL(135) | 2e30cfdc115db28e95f566426c5e954b30b59fad8499fe66c973fd88e7c3cc39 |

## 关键SHA256

- 全数据整包tar（multichannel+indep+t8文本）: 44f2a2a5652597c2f5536c40545b64d003e8c956c3f56405c80db8c74f8155b8（999290880字节，8块逐块+整包校验）
- E8整包tar: 222a3bb19f99f6a5ceab86e8e1593e577cf22a02a28656dfbc63b19086da0fb3
- E8sens整包tar: d32a3ca8f614769b7768a3b03a83fd51705e6cf6c68b88cdc92729d836c2a2a4
- 方案决策文件_全数据定稿_20261225.md: 0fc682db9db6f16e8d14dc7530b20c11bdfb21e03ed93b08c24937eaf52e1b87
- full_data_final.json: 13363414bc47115f97f6302a458ddcd73f5b4e3d91888447d12b612b9a3e47e1
- t10偏差记录: fb64c5f5f3b3c47dab55476fd3e84909906097c5bcfda4a55458327b4b0d7d29

## 大文件（仅MANIFEST，不上传Gitee）

- e8_1224：12权重5.78GB+36残差+Yseq（本地全量）
- e8_sens_1224：6权重2.89GB+18残差（本地全量）
- multichannel_1224：69权重8MB+80npy832MB（本地全量；S.npy/cache4派生缓存已清理，偏差留痕t12_manifest_deviations.json）
- indep_validation_1224：54残差+27c2权重（本地全量；E8权重引用e8_1224）
- joint_1224：48权重+48残差+5tgz（本地全量）
- gaspath_audit_features：14 features.npz 6.4GB（服务器保留）
- dyn_1360226：4大npz 1.7GB（服务器；PROVENANCE_LARGE.json）

## Gitee

repo: gitee.com/wei-xiaowei_1/tsfm-acpe 分支: experiment-minimal-verify
路径: results/gaspath_e8_lock_1224/（t1-t11全阶段文本）+ results/gaspath_data_audit_1224/（t9）
最终提交号以Gitee HEAD为准（见captain回报与t12任务输出）。论文TeX不在范围（Codex负责）。
