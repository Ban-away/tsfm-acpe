# 主配置消融与补充实验 —— 固定协议与统计检验族（预注册）

> 建立日期：2026-12-17（t1 准备任务）。依据《主配置消融与补充实验任务书_2026-12-17》。
> 本文件在运行前固定；运行后不得按结果更改检验族、指标或排除规则。
> 服务器实验根目录：`/root/autodl-tmp/code/runs/ablation_main_20261217/`（git 跟踪，checkpoints 除外）。
> 本地镜像：`方案与实验/实验结果/主配置消融_20261217/`。

## 1. 主配置（除研究因素外一律不变）

- 数据：N-CMAPSS DS02（`/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5`）；
  训练机组 [2,5,10,16,18]，测试机组 [11,14,15,20]；健康段 cyc<3；健康段 8:2 分训练/验证（1715/427 窗）。
- 窗口 W=60 / STR=60（无重叠）；14 传感通道 + 4 维工况；训练集全局标准化 + 编码器内部 IdentityNorm。
- Chronos-2 全解冻微调；L=64；FiLM `z'=z*(1+γ(c))+δ(c)`（`nn.Linear(4,128)` PyTorch 默认初始化，非零初始化）；
  MAE 重构；评分 = 逐元素平方误差时间均值→通道 max；KL β=1e-3；LR_enc=1e-3 / LR_head=5e-3；
  BS=64；WD=1e-3；EP=300；编码器梯度裁剪 1.0，**head 不裁剪**；阈值 = 训练机组健康验证集分数 P99（先验固定）。
- 种子：42 / 123 / 456 / 789 / 2024；以种子为配对与统计重复单位。
- Runner：`scripts/three_state_c0/p0_ncm.py`（与 `/root/autodl-tmp/scripts/p0_ncm.py` 副本 md5 一致），
  共享库 `scripts/three_state_c0/ablation_lib.py`；`--exp finetune`。
  代码版本见 §7 commit 记录。

## 2. 主指标与口径

- **主综合得分 paper5_full**（= 任务书 §2.3 五项等权）：
  `(F1 + PR-AUC_full + AUC_late + Precision + (1-FPR)) / 5`，
  固定工作点 **max 聚合 + 验证 P99**（runner 输出 `all_score_results["max_P99"]["paper5_full"]`）。
  PR-AUC_full 用全段标签 y；AUC_late 用晚段标签 yl。注意 runner 另有 `paper5`（晚段 PR-AUC 口径），**不作主指标**。
- **G3 主比较指标 = 晚段 AUC（max 聚合，阈值无关）**：restoreIN 归档缺 PR-AUC 且无 raw npz，
  按任务书 §5.2 主比较沿用晚段 AUC；paper5_full 仅作 G3 内部新臂间补充比较（F3b 族）。
- 补充报告：auc_full、auc_late、pr_auc_full、f1、precision、recall、fpr、阈值数值、收敛状态、训练耗时。
- **std 口径**：新汇总一律样本 std（ddof=1）并同时给出 ddof=0；历史归档 ± 值多为 ddof=0
  （已核验 restoreIN 0.8627±0.0062 与 full 0.9221±0.0083 均为 ddof=0），引用时注明，不得混用。
- 差值用未舍入值计算；逐种子差值、均值差、差值样本 std、配对 t、df、原始 p、Holm p 全部入 summary。

## 3. 复用归档映射（不重复训练）

| 臂 | 归档 | 种子 | 口径/限制 |
|---|---|---|---|
| full FiLM（G1/G2/G4 基准） | 本地 `实验结果/E3_工况处理四臂/e3_D_film_seed{42,123,456,789,2024}.json` + `raw_scores_D_film_seed*.npz`；统一分 `e3_fixed_rule_scores.json`（0.9221±0.0083，ddof=0） | 5 | max_P99 统一分含真实 PR-AUC_full；入族前须用 npz 复算 paper5_full 并核对 config 与主协议一致 |
| no FiLM（G1 辅助） | 同目录 `e3_A_none_seed*.json` + `raw_scores_A_none_seed*.npz`（0.8776±0.0047，ddof=0） | 5 | 同上 |
| restoreIN（G3） | 服务器 `runs/full_validation/ablation_unified_v3_gpu1.json`(seed42, exp=restoreIN) + `ablation_unified_v3_gpurIN_s{123,456,789,2024}.json` | 5 | **缺 PR-AUC、无 npz**，仅晚段 AUC 可用；核验件 `G3_norm_identity/summary/restoreIN_archive_verification.json`：均值 0.86271✓，ddof0 std 0.00620✓（ddof1=0.00693），config 与主协议一致，enable_in=true |
| full VAE（G2 基准） | 同 full FiLM（主配置即 full VAE） | 5 | 历史 noVAE（v3, seed42）仅作背景：其 lv 置零后 KL=0.5‖μ‖²≠0 且 head 裁剪口径不同，**不入 G2 检验族** |

## 4. 新臂定义与命令模板（t1 已实现并单测通过）

公共参数：`--exp finetune --ep 300 --gpu <0|1> --seed <s> --tag <arm_s> --out-dir <组目录>`（不加 `--head-clip`）。

| 组 | 臂 | 附加参数 | 研究因素 |
|---|---|---|---|
| G1 | scale-only | `--film-mode scale` | 仅缩放支路 `z*(1+γ(c))`，`nn.Linear(4,64)` 默认初始化，不生成平移参数 |
| G1 | shift-only | `--film-mode shift` | 仅平移支路 `z+δ(c)`，`nn.Linear(4,64)` 默认初始化，不生成缩放参数 |
| G2 | deterministic | `--vae-mode deterministic` | z=μ 不采样，KL 权重严格 0（不连入损失图）；to_logvar 保留仅作后验诊断（无梯度） |
| G2 | sample-noKL | `--vae-mode sample_nokl` | 保留重参数化采样，KL 权重严格 0 |
| G3 | perwin+ID | `--input-norm perwindow` | 逐窗逐通道标准化 `(x-mean_w)/(std_w+1e-6)`，内部仍 IdentityNorm；逐窗统计量**不恢复**，评分在逐窗标准化空间；工况向量仍用训练集全局统计量 |

约束（runner 已强制）：`--no-film` 不得与 `--film-mode scale/shift` 组合；`--no-vae`（legacy 口径）不得与
`--vae-mode` 组合；严格 VAE 臂禁止 `--head-clip`。
单元测试：`tests/test_ablation_arms.py`（17 项：公式/默认初始化/单支路参数量/采样开关/KL=0/无梯度/
逐窗标准化/legacy 逐位回归）。

## 5. 统计检验族（预先固定，Holm 校正只在族内）

配对 t 检验（同 seed 配对，双侧，α=0.05）；每族单一指标、单一协议；不同族不混合校正。

| 族 | 组 | 指标 | 检验（n=5 配对） | 校正 |
|---|---|---|---|---|
| F1 | G1 主 | paper5_full@max_P99 | full vs scale；full vs shift；scale vs shift | Holm(3) |
| F1aux | G1 辅助 | paper5_full@max_P99 | noFiLM vs full；noFiLM vs scale；noFiLM vs shift | Holm(3) |
| F2 | G2 | paper5_full@max_P99 | full vs det；full vs samp-noKL；det vs samp-noKL | Holm(3) |
| F3 | G3 主 | auc_late@max | main vs restoreIN；main vs perwin；restoreIN vs perwin | Holm(3) |
| F3b | G3 补充 | paper5_full@max_P99 | main vs perwin（仅两臂均有 PR-AUC） | 单检验，独立族 |
| F4 | G4 主 | paper5_full@max_P99 | latent vs concat；latent vs repr-FiLM；latent vs output-residual | Holm(3) |
| F4aux | G4 辅助 | paper5_full@max_P99 | concat vs repr；concat vs residual；repr vs residual | Holm(3) |
| G5 | 跨数据集 | 各数据集自定 | **每数据集独立族**，种子数 2–3 分别报告，不跨数据集合并配对 p | 族内 Holm |
| G6/G7 | 未见工况/长期 | 审计后预注册 | 划分与指标在运行前另行固定 | 另行固定 |

排除与失败规则（预注册）：
- 发散（loss 非有限或 >1e6，exit 3）：保留 `.diverged` 与 `per_seed/<tag>.FAILED.json`（含 loss 曲线），
  **不静默删除、不换配置重跑**；该 seed 从配对检验 listwise 剔除并显式报告实际 n 与剔除原因；
  若某臂发散 ≥2 种子，该臂结论降级为描述性。
- 缺字段/中断：记录原因，不得用均值补造逐种子数据。
- 试跑：首种子（42）试跑配置与正式一致，合格即纳入正式结果，不另换协议。

## 6. 结果目录结构（任务书 §11）

```
runs/ablation_main_20261217/<G1_film_branch|G2_strict_vae|G3_norm_identity|G4_mod_position>/
  configs/<tag>.json        # 完整参数+环境+commit+窗口数+起止时间
  logs/<tag>.log            # 启动器重定向 stdout/stderr
  checkpoints/<tag>.head.pt # head 权重(~11MB)；编码器权重默认不归档(477MB/run，磁盘约束，README 注明)
  raw_scores/<tag>.npz      # test: scores(max)/y/ye/yl/units/wt/sq_half(n,14,2)；val: val_scores/val_sq_half
                            # sq_half 可复算 max/mean/top3/latehalf 全部 4 种聚合与 PR-AUC
  per_seed/<tag>.json       # max_P99 主指标+阈值数值+收敛+耗时+loss/kl曲线+后验统计+film响应+参数量
  summary/                  # 均值/样本std/配对差/t/df/p/Holm p/族定义/排除记录
  figures/                  # 仅由 summary 生成
  README.md                 # 协议、状态、复现命令、口径与限制
```

单次运行元数据至少含：组、臂、seed、commit、数据路径、机组划分、窗口数、模型配置、GPU、EP、
阈值数值、运行状态、起止时间、输出路径（configs/per_seed 已覆盖）。

git 跟踪范围：仓库顶层 `.gitignore` 含 `*.npz`/`*.pt`，故 raw_scores 与 checkpoints **不入 git**，
随阶段性归档同步到本地（md5 校验）；git 跟踪 configs/logs/per_seed/summary/README/协议。

## 7. 代码版本与执行纪律

- 实验分支：`ablation-main-20261217`（自 `experiment-minimal-verify` @ 954e109 建立）。
  提交链：afe8e36（基线收编）→ c8edebd（新臂实现+单测+骨架）→ 27309e1（commit 回填）→
  db241a8（p0_gt.py 收编 + sota/ 忽略）→ 1174777（协议回填）→
  **f20acae（perwindow 测试侧变换修复；工作树干净，实验代码基线 = f20acae）**。
  runner 双副本 md5=4a38f9a3e555372442f95a620d51f517。
- 双卡仅并行**同组内不同臂**（G1: GPU0 scale / GPU1 shift；G2: GPU0 det / GPU1 samp-noKL）；
  首种子试跑合格后才排队其余种子。
- 磁盘：运行前 ≥5GB 空闲（t1 清理后见清理清单）；每 run 新增 ≈13MB（head ckpt+npz+json）；
  紧张时滚动归档到本地后清理，归档须 md5 校验。
- 任何新增结论在结果复核前不写入论文。

## 8. t1 核验记录（2026-12-17）

- restoreIN 5 种子晚段 AUC(max)：0.870366/0.852322/0.860248/0.867036/0.863599 →
  均值 0.862714（=任务书 0.8627✓），ddof0 std 0.006198（=0.0062✓），ddof1 std 0.006930；
  config 全部与主协议一致（EP300/W60/STR60/BS64/LR1e-3/5e-3），enable_in=true；
  缺 PR-AUC 且无 raw npz → 主比较仅用晚段 AUC（F3 族）。
- 单元测试 17/17 通过（服务器 CPU，torch 2.8.0+cu128）；参数冒烟 4 项非法组合均正确拒绝（exit 2）。
- legacy 回归：默认参数下新 UnifiedHead 与原内联实现 state_dict 与 forward 逐位一致。
- 历史 noVAE 混杂确认：legacy noVAE 的 KL=0.5‖μ‖²（非 0）——G2 严格臂已消除。

COMMIT_RECORD: branch=ablation-main-20261217, base=954e109 (experiment-minimal-verify),
code_commit=c8edebd（新臂实现+单测+骨架），tree_clean_baseline=f20acae（2026-12-17，含 perwindow 测试侧修复）。
