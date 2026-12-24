# 归档清单（ARCHIVE_MANIFEST，t4，2026-12-24）

## 阶段证据与清单SHA256

| 阶段 | 本地目录 | 清单 | 清单SHA256 | 条目 |
|---|---|---|---|---|
| E1复核 | joint_1224/ | SHA256SUMS.txt | 2172d0669b9d6ad2dcad237624dfa3800df32d0aa19a9299b28d4d03cec5f496 | 222 |
| E8复现(冻结) | e8_1224/ | SHA256SUMS.txt | f386a4763b0e738d1b72163e1d876486c3d03ecefa70d15d0748ff8084e2edbd | 141 |
| E8复现(全量) | e8_1224/ | SHA256SUMS_FULL.txt | f199dc1cdafe7fefdb952380e842aedc52c2787568cc79a5806d2b4823c7b0ec | 187 |
| E2决策 | e2_decision_1224/ | SHA256SUMS.txt | 6236e261dd12c76a450ec03d2319b430d8f6c9ba4adec46a18e7048a19a4ca1a | 12 |

## 服务器证据（保留，未清理）

- /root/autodl-tmp/e8_1224（7.4GB，141项冻结清单+全量184项；12run全权重/残差/日志）
- /root/autodl-tmp/joint_1224（316MB，201项）、stage5_1224（8GB）、age_1224（391MB）、dyn_1360226（1.8GB，含4大npz）
- 独立验证预备：e8_1224/INDEP_READY.md + indep_*（HOLD硬门控，LOCK_RELEASED absent，0/9 ready）

## 关键结果文件SHA256

- e8_summary.json: e9c4279422546da637f99f1f15cca7f9f285fbc92c1170c15208b566bb40f0bb
- e8_methods.csv: 80599f82593c67f9738258de4bb115d6cdf63c9f270bd8efe427bf9236766e19
- 方案决策文件_20261224.md: 73031e159dda3e35193ab94e73ab99c8b68961728b087e2152efa480989d742c
- lock_conditions.json: 31652e73a33ad27df9513670cc95183100579e48d7afa2aecb6c9f9ff0b04f25
- frozen_protocol.json: 40b5cf6ffb82e0daf0c3bd4ab0cc54912ffbaede8444bf08a3a7b2be3c591072
- E8整包tar: 222a3bb19f99f6a5ceab86e8e1593e577cf22a02a28656dfbc63b19086da0fb3

## 锁定条件最终状态

formally_all_six_met=true；independent_validation=**HOLD**；lock_released_recommended=false。
阻塞：E2选择标准无达标结构 / age门控未满足 / labels 0/9 ready。解锁路径A（证据）B（授权）。

## Gitee

repo: gitee.com/wei-xiaowei_1/tsfm-acpe 分支: experiment-minimal-verify 路径: results/gaspath_e8_lock_1224/
提交号：e1f5b58e9cf2805da8bf1db65a9d4c4419ef005a（归档提交，b5f4797..e1f5b58快进推送成功；本行为回执提交补记）。大权重/残差/npz仅SHA256清单。
