# P0-C 外部数据标签核查 + 历史消融纠正复核（2026-12-18）

总方案§3.3。CPU审计，未占GPU，G6运行中输入未触碰。

## 核心结论

1. **G5 192份输出审计表**（13数据集）：npz标签与重建100%一致，无空集，窗口不跨机组/文件；UCI525有1段跨文件晚段（差2窗，|Δauc_late|≤0.0094），逐文件替代口径已备。FD002全段==晚段（47/47）；majority≠any（47/91）。Zenodo三组各仅2负例。
2. **DS04/DS07同型off-by-one bug**：测试窗误标651/525，训练/验证0变化；两处旧缓存10/10机组需更正；全部对照同更正（工作点重建+核定标签）：DS04 A 0.7271±0.0141/D 0.7922±0.0124，D−A +0.0651 p=0.000299 n5；DS07 A 0.7972±0.0241/D 0.8740±0.0059，D−A +0.0673 p=0.001664 **n4**（s456补跑再发散ep167保留）。更正标签CSV已备，旧缓存只读。
3. **UCI525冻结参照版本**：历史期P95=6.1933冻结（全局6.1374含未来）；测试153窗87正例不变；训练健康窗189/62（原186/61）；15份基线重跑+FiLM重评分（测试标签不变→FiLM值不变）；受控漂移另列。
4. **G1-G4纠正复核**：43 run独立重算与rescored 0差异；配对/Holm与paired.csv 0差异，任务给定值全合（no 0.0168/scale 0.2158/shift 0.3424/det 0.1608/sampnokl 0.9148/concat 0.2473/resid 0.4859）；F4保守三族0.3710/0.9719；repr五次发散不计零分。
5. **前向/反传核查**：镜像单测27项+独立动态梯度21项全过；ckpt film形状scale/shift=(64,4)；**use_film元数据为args级标志，G4位置臂实际latent FiLM关闭（无梯度）——不得只读use_film**。

## 文件

- `P0C_核查报告_2026-12-18.md` — 主报告（审计表/DS04-07更正/UCI525冻结/消融复核/梯度核查/移交）。
- `g5_protocol_table.json`、`external_audit/uci525_late_sensitivity.json`
- `ds04_ds07_correction.json`、`ds04_ds07_correction/labels_DS0{4,7}_v2_corrected.csv`
- `uci525_frozen/`（frozen_protocol.json、film_frozen_rescored.json、15份基线json+npz、summary、meta）
- `ablation_corrected_verify.json`（43run重算+配对+config审计+ckpt形状）
- `grad_participation_audit.json`（21项动态梯度检查）
- `scripts/`（grad_audit.py、verify_ablation_corrected.py、g5_protocol_table.py、p0c_ds04_ds07.py、p0c_uci525_frozen.py、p0c_supplement.py）

## 服务器对应位置

`/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/`下`p0c_external_audit/`、`p0c_ds04_ds07_correction/`、`p0c_uci525_frozen/`。

## 移交

integrator：DS04/DS07用更正后值（DS07 D n=4注明）；UCI525冻结口径+晚段披露；FD002"两种标签相同"限全段==晚段；Zenodo小样本；F4两比较校正+保守敏感性。runner：DS04/DS07后续用v2更正标签；严格冻结UCI525 FiLM可选重训3种子。