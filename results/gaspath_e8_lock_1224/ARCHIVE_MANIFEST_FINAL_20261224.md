# 归档总清单 · 最终定稿（ARCHIVE_MANIFEST_FINAL，t7，2026-12-24）

本文件为 gaspath-e8-lock-1224 全部实验归档的最终整合清单（t4清单 ARCHIVE_MANIFEST_20261224.md 为历史版本保留）。
本地归档根：方案与实验/03_评审与修订/燃机退化研究路线论证_20261223/公开数据与模型设计/。
服务器证据：/root/autodl-tmp/（connect.nmb1.seetacloud.com:33261），证据目录原样保留。

## 最终决策（路径A定稿）

- **独立验证 STOPPED**（用户/Codex路径A裁定 + t6 gate_passed=false + t5追上判据False + t9 NOT_SUFFICIENT）；不签发LOCK_RELEASED。
- 早期检测=应用探索/案例分析/开放挑战；主贡献=运行条件引导健康基准建模与动态响应校正。
- 定稿文件：e2_decision_1224/方案决策文件_路径A定稿_20261224.md + routeA_final.json（七项主成果+锁定条件最终状态）。
- 原冻结记录（方案决策文件_20261224.md 含t5附记、lock_conditions.json）不反向修改。

## 阶段清单与SHA256

| 阶段 | 目录 | 清单 | 清单SHA256 |
|---|---|---|---|
| E1复核(t1) | joint_1224/ | SHA256SUMS.txt(222) | 2172d0669b9d6ad2dcad237624dfa3800df32d0aa19a9299b28d4d03cec5f496 |
| E8复现(t2) | e8_1224/ | SHA256SUMS.txt(141冻结) | f386a4763b0e738d1b72163e1d876486c3d03ecefa70d15d0748ff8084e2edbd |
| E8复现全量 | e8_1224/ | SHA256SUMS_FULL.txt | f199dc1cdafe7fefdb952380e842aedc52c2787568cc79a5806d2b4823c7b0ec |
| E2决策(t3) | e2_decision_1224/ | SHA256SUMS.txt | ae6ff23ea422ae8a01856a4a634c8a6cfac0315d280fe1fa853f4587211a2fd0 |
| E8敏感性(t5) | e8_sens_1224/ | SHA256SUMS.txt(69冻结) | 56c4396696118147d6719add562ccfa3223e235d295f62d85f9a0c25b1d44352 |
| E8敏感性全量 | e8_sens_1224/ | SHA256SUMS_FULL.txt | 434efd3e2b2c753a9fd5f18063e3180639c1795fc45170b227478cd7fc1f7b69 |
| 检测应用探索(t6) | detection_appexplor_1224/ | SHA256SUMS.txt | e886f20825670dd80e51f4bac1c326cf74405063409a904610e94a893e76fe65 |
| 数据审计(t9) | gaspath_data_audit/ | SHA256SUMS.txt | 0832f0a3162cf06fb0fdb594bc3d94d35839defd0478b7e9701f82d969d4415a |

## 关键结果文件SHA256

- 方案决策文件_路径A定稿_20261224.md: 07696b19552a8062008db588f16aba83cbe63b8cd4ded4afe039914366513fa0
- routeA_final.json: 5bb9954f95a29f0b0e9747c7d8902d5725090389f3fc5e6d8ba877bbaf40acc1
- 方案决策文件_20261224.md（含t5附记）: 780d7d9a5ccee8ebcd812c4fdc6fa66c9daf3ff31dfc69d7fbaaf42aec034ca8
- lock_conditions.json: 31652e73a33ad27df9513670cc95183100579e48d7afa2aecb6c9f9ff0b04f25
- sens_verification.json: 3d0a565811400e32301eb425f312d2b1ab48a67142b01f88d77b08c6563d759d
- sens_caught_up.csv: ca26b29f61b9e88649d8d4aa152662a94e0fc11a37c6279ff67471f44c3915ff
- gate_evaluation.json: 065dd26eb7f3472217695c8469f191652120abecdc0126e07f679ba4b5848a54
- e8_summary.json: e9c4279422546da637f99f1f15cca7f9f285fbc92c1170c15208b566bb40f0bb
- frozen_protocol.json: 40b5cf6ffb82e0daf0c3bd4ab0cc54912ffbaede8444bf08a3a7b2be3c591072
- E8整包tar: 222a3bb19f99f6a5ceab86e8e1593e577cf22a02a28656dfbc63b19086da0fb3
- E8sens整包tar: d32a3ca8f614769b7768a3b03a83fd51705e6cf6c68b88cdc92729d836c2a2a4

## 大文件（仅MANIFEST，不上传Gitee）

- e8_1224：12权重5.78GB+36残差+Yseq（本地全量；SHA256SUMS/FULL）
- e8_sens_1224：6权重2.89GB+18残差（本地全量；SHA256SUMS/FULL）
- joint_1224：48权重+48残差+5tgz（本地全量）
- dyn_1360226：4大npz 1.7GB（服务器；PROVENANCE_LARGE.json）
- gaspath_audit_features：14 features.npz 6.4GB（服务器；t8 SHA256SUMS）

## Gitee

repo: gitee.com/wei-xiaowei_1/tsfm-acpe 分支: experiment-minimal-verify
路径: results/gaspath_e8_lock_1224/（E1/E8/E2/t5/t6/路径A定稿）+ results/gaspath_data_audit_1224/（t9）
提交号以Gitee HEAD为准（见captain回报与t7任务输出）。论文TeX不在范围（Codex负责）。
