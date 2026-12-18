# G6 未见工况插值/外推（INTERP/EXTRAP 各 20 run + CTRL 复用）

> 状态：**执行中**（2026-12-18 启动）。划分依据：auditor t7 `G6_划分方案_2026-12-17.md`（sha256=2a3157de…424e4e，独立复算 PASS）。
> 本 README 在结果产出前预注册统计族；运行后不得更改。

## 协议（G6_划分方案 §2.4，与主配置一致除留出外）

- INTERP：留出 alt∈[22000,24000)×Mach∈[0.60,0.65) 健康窗 109/2142（5.1%），剩 train1628/val405；区域测试窗 1344。
- EXTRAP：留出 alt≥29000ft 健康窗 299/2142（14.0%），剩 train1476/val367（g6_splits.json 逐机组和实证；原 prose 1474/369 系笔误已订正）；区域测试窗 2051。
- 标准化=训练机组全行统计仅剔留出区域行（行级 4.7%/11.4%）；验证=每机组剩余健康窗前 20%；阈值=验证 P99 固定；max 聚合。
- 臂：nofilm/scale/shift/full × 种子 42/123/456/789/2024；`--holdout interp|extrap`（固定划分断言：窗数/行数/区域数与 g6_splits.json 一致才开训）。
- 主指标=**区域子集** paper5_full@max_P99；副指标=全测试集同指标；逐机组 breakdown、阈值稳定性、探针网格 γ/δ 响应必报。
- CTRL：复用 G1 四臂模型同区域子集事后评测（0 新训练）；full/no 的 CTRL 工作点不可复算（E3 未归档验证分数），仅排序指标，如实标注。
- 混杂声明：训练窗减少为留出固有代价；外推仅覆盖高度边界，不推广任意未见工况；插值/外推分别报告不合并。

## 预注册统计族（结果产出前固定）

- **G6I-F**：INTERP 组内 full vs nofilm / full vs scale / full vs shift（区域 paper5_full，配对 t，Holm3）。
- **G6E-F**：EXTRAP 组内同上（Holm3）。
- CTRL 配对差（重训−CTRL，区域 auc_late，逐种子）：**描述性**（含留出预算代价，不作正式检验族；正式跨组推断由 integrator 另行预注册）。
- 发散规则：同 PROTOCOL（listwise 剔除显式 n；臂 ≥2 发散降级描述性；FAILED.json 保留）。

## 标签纠正与结论限定（2026-12-18 captain 指令，统计前固定）

- **标签定论**：训练 1715/验证 427 窗逐窗对比旧标签 0 变化（全健康 y=0）→ 训练/模型选择/阈值/预测均不变，**G6 分数可复用无需重训**；bug 仅影响测试标签（444 窗 y、222 窗 yl 纠正）。
- **收尾统计用核定标签重评分**：`label_correction/corrected_labels.npz`（源：复核 windows.csv，与 G1 npz 窗序逐位对齐验证 PASS）；重训端与 CTRL 端两端都更正；**预测 npz 只读不改**；old/old_late 重算保留作历史对照并与 per_seed 旧指标交叉核对。
- 区域分母（核定）：INTERP 全段 914/晚 425（n1344）；EXTRAP 全段 1390/晚 914（n2051）；u14 两区 0 窗、u15 EXTRAP 仅 2 健康窗——逐机组明细必报分母，小样本机组结论降级描述性。
- **结论仅限窗口平均工况**（文档§3.2）：保留窗中 INTERP 14/1628、EXTRAP 57/1476 窗含区域内瞬时点（auditor 核定），**不得声称逐点隔离**；逐点隔离另建剔除全部跨界窗协议（t18）。
- 指标确认：paper5_full=(f1+pr_auc_full+auc_late+prec+(1−fpr))/5 即文档综合得分，G6 与 P1-A 同口径。
- 主配置综合分纠正后 **0.9231**（非 0.9221），论文数值以复核 paired.csv 为准（integrator 落实）。
- 收尾链健壮性（四情形）：异常退出（无生产者+缺件→AUTOFINISH_FAILED）/单有效种子（降级描述性）/文件损坏（异常→FAILED）/下游统计失败（不打印 DONE）；36h 截止防无限等待。

## 执行

- GPU0=INTERP 20 run（full s42 试跑 09:32 起→门控排队其余 19）；GPU1=EXTRAP 20 run（DS07 重跑→CNN-AE 3 种子→EXTRAP full s42 试跑→门控其余 19）。
- 自动收尾链：40 run 终态→trial_check_g6→g6_ctrl_eval→g6_stats（summary/g6_summary.json + g6_group_table.md + g6_ctrl_eval.json）。
- 复现：`p0_ncm.py --exp finetune --ep 300 --seed <s> --tag g6_<grp>_<arm>_s<s> --holdout <grp> [--no-film|--film-mode scale|shift] --save-ckpt full --out-dir <本目录>`。
- 权重政策（captain 2026-12-18 决策，见上级 CKPT_POLICY.md）：已完成 26 run head-only+重训复现说明（论文注明"检测头归档+编码器可经 config/seed 重训复现，非逐位权重存档"）；剩余 14 run 及新任务一律 full（encoder+head+标准化参数+阈值），滚动归档校验后删服务器。
