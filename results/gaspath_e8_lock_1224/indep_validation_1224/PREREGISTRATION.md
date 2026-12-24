# t11 独立子集扩展验证 — 预注册协议（PREREGISTRATION）

日期：2026-12-24 · 执行：modeler · 团队 gaspath-e8-lock-1224 · attempt 1
授权：captain 自主决策 + 用户明确授权（应用探索/全面表征，**非早期检测验证**）。t9 审计：完备性 PASS，早期检测充分性 NOT_SUFFICIENT。

## 1. 子集（9 独立子集）
N-CMAPSS：DS01 / DS03 / DS05 / DS06 / DS08a / DS08c
AGTF30：HPT / LPCHPC / ALL
（开发集 DS02/DS04/HPC/HPTLPT 已在 t10/E1/E8 完成，不重复。）

## 2. 机组划分（预注册固定，不调参）
规则：dev 分区机组按编号排序，**末位 dev 机组→val，其余 dev 机组→train；test 分区机组→test**。
- 该规则的训练/验证/测试划分逻辑已用 DS04 官方划分**逐位验证**（label 构建器复现 DS04.json：449 行，field_mismatch=0，elapsed_diff=0）。
- train/val 仅健康航班（hs=1），test 含完整健康→退化过程；机组互斥；不跨航班。
- 航班级 label 语义：hs=A[:,3]；健康 elapsed=-1；退化 elapsed=航班中点 (b+n/2−onset)/(end−onset)；ph=sha256(W[b:b+n])；仅 n≥128 航班。
- 各子集机组数：N-CMAPSS dev 6–9 / test 4–6；AGTF30 dev 42 / test 18（val 机组 60）。

## 3. 窗口/归一化/静态基准（复用冻结逻辑）
- 窗口：128s 上下文，60s 判断间隔，ends=arange(b+127,b+n,60)，不跨航班（prep.py 逐式）。
- 归一化/静态基准：健康训练窗 center/sd（工况）、ym/sy（响应）、三次完全多项式岭回归 beta（正则 .001）、scale=健康训练静态残差逐通道 std（dynamic.py 逐式）。
- 动态分组 cut=健康训练 TRA/N1_target 最近 60s 极差 P75（dynamic.py）。
- range.npz：strength=digitize(工况 128s 极差 max, 训练 [.25,.5,.75] 分位)（control.py 逐式）。

## 4. 两方案（同协议公平比较）
- **current = c2 多通道**：W4 工况 + X_s14 物理传感器历史（8 点滞后差特征），掩码重构式——预测目标响应时 mask 目标通道自身 + 代理组（健康训练 affine R²≥0.9999，限 X_s 内；Ps30↔P40）。共享 E1 冻结 4 工况 Chronos-2 缓存（前 11 层 fp16）。head-only：8 epoch，AdamW lr .003 / wd .001，BS384，L1，clip 1.0，1200 健康验证窗选轮（rng42）。残差 e=res−pred*scale（sy 归一）。
- **original = E8 原方案**：Chronos-2 全微调 + IdentityNorm + UnifiedHead（full VAE + full FiLM + 解码器），MAE 重构 + KL beta 1e-3，lr_enc 1e-3 / lr_head 5e-3，WD 1e-3，BS64，cosine，enc clip 1.0（head 不裁剪），8100 优化步预算，最终轮权重。异常分数=重构误差，残差映射回 E1 归一 Y 空间（e8_train.py 逐式）。
- 种子 42/123/789。9 子集 × 2 方案 × 3 种子 = 54 run。

## 5. 禁输入（t9 裁定，固定）
- **X_v14 虚拟传感器 / T10 部件效率流量修正量 禁作检测输入**（X_v 仅事后诊断参照；T 为退化标签）。
- 可容许输入 18 = W4 + X_s14；目标 5 健康响应（Wf/T50/T30/Ps30/Nf）。
- c2 仅用 X_s14（避 AGTF30 X_v W31/W32 全 NaN）；退化标签/hs/elapsed/HI/RUL/裕度不进输入。

## 6. 评估（冻结 measures.score，不变）
- 阈值=健康验证机组 P99（higher）；连续三次同航班越限报警，航班边界清零；fp100=健康事件/健康点×6000。
- 先种子后机组等权汇总（evaljoint mean）。
- 指标：健康误差 err/dynerr/lowerr/nearerr、早期( elapsed<0.1)/晚段(≥0.1)/全段 AUC、by10/by20/clean10/hit/hours、fp100、机龄负对照（累计时间 time-only 偏相关）。逐机组保存。

## 7. 严禁反向调参
预注册固定：**严禁据独立子集结果反向调参/调阈值/改结构/改划分**。失败留证不补造。

## 8. 诚实报告范围
扩展验证作**应用探索/全面表征**，不宣称早期检测全面优于原方案。早期 AUC 预期近随机（t8/t9/t10 已证 data-inherent 弱）；重点如实报告健康基准误差/晚段/全段 AUC 改善与机龄混淆。DS02 clean10=0 / DS04 机龄混淆已知。

## 9. 交付
indep_validation_1224：config/命令/日志/权重/逐点残差/指标/SHA256 + 逐子集结果 + 多通道 vs 原方案对比 + 门控状态。