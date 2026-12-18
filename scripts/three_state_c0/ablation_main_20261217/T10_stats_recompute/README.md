# T10 统计独立复算（G1–G4）

> 任务：t10《G1-G4 统计复算+四臂汇总表/支路贡献图》。执行：integrator，2026-12-18。
> 本目录为**独立复算件**：不转抄 per_seed 指标，全部由 raw npz 重新计算；既有各组 `summary/g*_summary.json`
> 保持原样（服务器同步件），仅作交叉核对对象。复算与既有汇总**逐项一致**（见 `t10_verification.json`）。

## 文件清单

| 文件 | 内容 |
|---|---|
| `t10_recompute.py` | 复算脚本（本地运行，numpy/scipy/sklearn；只读输入，输出本目录与 G1 figures） |
| `t10_figures.py` | 支路贡献图脚本：**只读** `g1_summary_recomputed.json` 生成图 |
| `g1_summary_recomputed.json` … `g4_summary_recomputed.json` | 各组复算统计：逐种子值/均值/样本std(ddof1)+ddof0/逐种子差值(未舍入)/均值差/差std/配对t/df/p原始/p_Holm/族定义/发散与排除记录/复用臂溯源 |
| `t10_verification.json` | 全部核验：34个收敛run npz→指标逐项核对、sq_half重建max分数、P99阈值复算、标签/机组/时间索引逐位一致、config协议核对、E3/restoreIN复用核对、与既有汇总交叉核对、cc参考本地源复核 |
| `g1_four_arm_table.md` | G1 四臂汇总表（含参数量/支路响应/发散记录/BS8敏感性） |
| `g2_three_arm_table.md` | G2 三臂汇总表（含后验收缩诊断） |
| `g3_2x2_table.md` | G3 2×2 归一化对照表（F3 auc_late 主比较 + F3b 补充） |
| `g4_position_table.md` | G4 位置对照表（含参数量/训练与评测开销/cc混杂参考） |
| `t10_all_groups_overview.md` | 跨组全臂总览 + 检验族结论速览 |
| `../G1_film_branch/figures/g1_branch_contribution.{png,pdf}` | 支路贡献图（由统计文件生成） |

## 复算方法（与预注册 PROTOCOL.md 一致）

1. **新run（34个收敛）**：由 `raw_scores/<tag>.npz` 复算——
   - max 聚合分数双路核对：npz `scores` 与 `sq_half` 半窗均值重建（最大差 5.96e-7，float32 精度内）；
   - 阈值 = `percentile(val_scores, 99)`，与 per_seed 阈值差 = 0；
   - 混淆矩阵（pred=scores>thr，全段标签 y）→ F1/prec/rec/fpr/fnr/acc；
   - `roc_auc_score`/`average_precision_score`（sklearn）复算 auc_full(y)/auc_late(yl)/pr_auc_full(y)/pr_auc(yl)；
   - 综合得分由指标复算：`paper5_full=(F1+PR-AUC_full+AUC_late+Precision+(1-FPR))/5`，另核对 paper5/composite_5/composite_8；
   - 与 per_seed `primary_metrics` 逐项差 = **0.0**（34 run 全部）。
2. **复用臂**：
   - full FiLM = full VAE = G3 main = G4 latent = E3 `D_film` 同一组 5 种子运行；no FiLM = E3 `A_none`。
     config 与主协议逐项核对（W60/STR60/EP300/BS64/L64/β1e-3/WD1e-3/LR1e-3/5e-3/mae/DROP0.2）、seed 核对、
     npz 标签与新 run 逐位一致；由 npz 复算 pr_auc_full/auc_full，auc_late 用新 run npz 的 yl（E3 npz 无晚段标签，
     全段标签已逐位核对一致，标签由协议固定）；工作点指标由 TP/FP/FN/TN 复算；paper5_full 复算与 t2 核验件差 < 1e-8，
     与统一分 4 位小数归档值最大差 5.24e-5（D_film s456，t2 门限 5e-4 内；老 3 种子固定值 PR-AUC 取自原 E3 运行实际值）。
   - A_none s456 为 BS8 归档（已知偏差）：BS64 补跑 `g1_no_s456` ep34 发散 → no 臂 n=4；BS8 仅敏感性（不入正式检验）。
   - restoreIN：t1 核验件（源 json 在服务器，缺 PR-AUC 无 npz）→ 仅 auc_late 入 F3；均值 0.862714、ddof0 std 0.006198、ddof1 0.006930 复算一致。
3. **统计**：以种子为配对单位；均值/样本 std(ddof1) 并附 ddof0；逐种子差值用未舍入值；配对 t 双侧；
   族内 Holm（F1/F1aux/F2/F3/F4/F4aux 各 Holm(3)，F3b 单检验独立族）；发散种子 listwise 剔除并显式报告 n 与原因；
   臂发散 ≥2 种子降级描述性（repr 臂 5/5 发散，n=0）。
   **Holm 口径**：不可检验比较（n=0 描述性）不参与族内校正（与 t5 既有口径一致）；
   另附保守口径（不可检验按 p=1 计入 Holm(3)）于 `g4_summary_recomputed.json` 的 `holm_sensitivity_conservative`，两种口径结论相同（均不显著）。
4. **失败/发散记录**：7 条 FAILED 全部保留（g1_shift_s42 ep73、g1_no_s456 ep34、g4_repr×5 ep5/7/9/36/49），不静默删除、不补造。

## 结论速览（复算确认）

- **F1 全不显著**（p_Holm 0.217/0.321/0.159）→ 不得写"双支路均独立必要"，提示功能冗余；shift 在 4/4 共同种子高于 scale。
- **F1aux no vs full 显著**（Δ−0.0461，p_Holm=0.0154）→ 条件化通路整体有贡献；no vs scale/shift p_Holm=0.066 不显著。
- **F2 全不显著**（0.150/0.878/0.360）→ 变分组件为辅助正则；sample-noKL≈full（Δ+0.0009）→ KL 约束本身贡献极小；
  后验：det logvar≈0/σ≈1（无梯度），sampnokl logvar −11.9~−13.5/σ 0.0022~0.0065（无 KL 方差塌缩）。
- **F3 三项全显著且 5/5 方向一致**（2.27e-7/4.96e-9/1.08e-7）；F3b Δ+0.3185 p=2.82e-7 → 内部恒等映射必要且全局标准化独立必要（分离归因）。
- **F4/F4aux 可检验比较全不显著**（0.237/0.437/0.169）；repr 5/5 发散 vs latent 5/5 稳定 → 位置选择首先是稳定性问题；
  等容量对照未做，性能结论限定当前实现。concat 开销：训练 +33.6%、评测 +35.0%（相对 resid 臂均值，resid 与 latent 开销相同）。

## 复现

```bat
python t10_recompute.py   :: 复算+核验+表格（退出码0=ALL_OK）
python t10_figures.py     :: 只读 g1_summary_recomputed.json 生成支路贡献图
```

## 限制（如实保留）

- restoreIN 无 raw npz、缺 PR-AUC：只能复算晚段 AUC，不能纳入 paper5_full 比较（F3b 仅 main/perwin）。
- E3 归档 config 无 head_clip 字段（早于该 flag 的 runner）；t2 已核验其与主协议一致（head 不裁剪）。
- G4 等容量对照未做；cc 参考臂（head-concat+head_clip=true）为混杂口径，仅描述性参考，不入检验族。
- 本目录复算件未覆盖服务器 `summary/` 原件；论文引用以本复算件与原件一致的数值为准（两者逐项一致）。