# t11 独立子集扩展验证报告（indep_validation_1224）

日期：2026-12-25 · 执行：modeler · 团队 gaspath-e8-lock-1224 · attempt 2
授权：captain 自主决策 + 用户明确授权（**应用探索/全面表征，非早期检测验证**）。t9：完备性 PASS，早期检测充分性 NOT_SUFFICIENT。
子集：N-CMAPSS DS01/DS03/DS05/DS06/DS08a/DS08c + AGTF30 HPT/LPCHPC/ALL（9 独立子集）。种子 42/123/789。GPU 0/1/2/3/4。

## 1. 配置（预注册固定，严禁反向调参）
- **current = c2 多通道**：W4 工况 + X_s14 物理传感器历史（8 点滞后差），掩码重构式（预测目标响应 mask 自身+代理组 Ps30↔P40，限 X_s）。共享 E1 冻结 4 工况 Chronos-2 缓存。head-only 8ep/AdamW .003/.001/BS384/L1/clip1/1200 健康验证选轮 rng42。
- **original = E8 原方案**：Chronos-2 全微调 + IdentityNorm + UnifiedHead（full VAE+FiLM+解码器），MAE 重构+KL 1e-3，lr_enc 1e-3/head 5e-3，WD 1e-3，BS64，cosine，enc clip1.0，8100 步预算，最终轮权重，重构误差分数映射回 E1 归一 Y 空间。
- **禁输入（t9）**：X_v14/T10 禁作检测输入；可容许 W4+X_s14；目标 5 响应。
- 9 子集 × 2 方案 × 3 种子 = **54 run 全部完成，无失败**（c2 27 + E8 27）。

## 2. 数据基础与预检（CPU，通过）
- label 构建器逆向 role_pilot 语义并**逐位复现 DS04.json**（449 行，field_mismatch=0，elapsed_diff=0）后生成 9 子集 labels。
- 机组划分预注册：dev 排序末位→val 其余→train；test 分区→test。train/val 全健康、机组互斥、不跨航班、stride60、首窗 127。
- 统一管线复用 prep/dynamic/prep_yseq/control 验证逻辑建 npz/meta/static/Yseq/e8stats/range/X_s14 特征。修正 float32 原位归一化精度约定（dynamic.py x-=center 保持 float32），9 子集 meta selfcheck=0.0。
- 窗数：N-CMAPSS train 15k–28k/test 35k–70k；AGTF30 train ~130k/test 180k–228k。

## 3. 结果（冻结 measures.score，先种子后机组等权 mean）
| 子集 | 方案 | dynerr | earlyauc | lateauc | full auc | fp100 | by10 | clean10 |
|---|---|---|---|---|---|---|---|---|
| DS01 | c2 | **.0058** | .5935 | **.9260** | **.8914** | 5.00 | .250 | .000 |
| DS01 | e8 | .1097 | .5288 | .7960 | .7683 | 0.00 | .000 | .000 |
| DS03 | c2 | **.0065** | .5377 | **.8760** | **.8422** | 8.82 | .667 | .000 |
| DS03 | e8 | .0617 | .5039 | .8251 | .7931 | 0.00 | .000 | .000 |
| DS05 | c2 | **.0063** | .5841 | **.9063** | **.8749** | 7.25 | .417 | .000 |
| DS05 | e8 | .0423 | .5488 | .8455 | .8165 | 0.15 | .000 | .000 |
| DS06 | c2 | **.0063** | .5343 | **.8917** | **.8562** | 5.01 | .417 | .000 |
| DS06 | e8 | .0637 | .5178 | .8134 | .7839 | 0.32 | .000 | .000 |
| DS08a | c2 | **.0077** | .4695 | **.7633** | **.7340** | 3.47 | .333 | .000 |
| DS08a | e8 | .0954 | .4734 | .7001 | .6774 | 0.00 | .000 | .000 |
| DS08c | c2 | **.0089** | .4793 | **.8139** | **.7796** | 10.69 | .833 | .083 |
| DS08c | e8 | .0985 | .4498 | .7178 | .6904 | 0.32 | .083 | .083 |
| HPT | c2 | **.0063** | .6438 | **.9779** | **.9454** | 4.02 | .500 | .185 |
| HPT | e8 | .1383 | .5495 | .8496 | .8204 | 0.49 | .093 | .056 |
| LPCHPC | c2 | **.0057** | .6338 | **.9677** | **.9343** | 16.09 | .685 | .111 |
| LPCHPC | e8 | .0537 | .5435 | .8635 | .8313 | 0.43 | .148 | .111 |
| ALL | c2 | **.0053** | .5329 | **.9625** | **.9191** | 2.86 | .259 | .093 |
| ALL | e8 | .0782 | .5204 | .8625 | .8278 | 0.07 | .000 | .000 |

### 机龄负对照（健康窗 score vs 累计运行时间 Spearman，机组中位）
ALL −.035 / DS01 −.024 / DS03 −.039 / DS05 +.101 / DS06 +.081 / DS08a −.139 / DS08c −.210 / HPT +.088 / LPCHPC +.043。

## 4. 结论（如实，应用探索/全面表征）
1. **健康基准误差：c2 多通道在全部 9 子集大幅优于 E8 原方案（dynerr 低 6–22 倍）。** 这是运行条件引导+多通道健康基准建模的核心优势，跨 N-CMAPSS 与 AGTF30 一致。
2. **晚段/全段 AUC：c2 在全部 9 子集领先 E8（晚段 +.05–.13，全段 +.05–.13）。** 已建立退化的检测 c2 更优。
3. **早期检测：双方近随机（early AUC .45–.64），c2 略高但无实质突破。** 模型级确认 t8/t9「早期信号 data-inherent 弱」，**不宣称早期检测优于原方案**。AGTF30 HPT/LPCHPC c2 early .64/.63 仍仅中等。
4. **误报权衡：c2 fp100 偏高（2.9–16）vs E8 近零（0–0.5）；但 E8 及时检出 by10 近零，c2 by10 .25–.83 更高。** c2 更紧健康基准抬升归一化健康尾部→更多越限；E8 高误差阈值宽松→少误报但也少检出。clean10 双方均低（c2 0–.19，E8 0–.11），零误报及时检出仍是开放挑战。
5. **机龄混淆：健康窗 age Spearman 混合（−.21–+.10），无一致降低；DS08c −.21 提示机龄反相关仍在。** 富通道未解决机龄混淆（与 t9/t10 一致）。

## 5. 门控状态
早期检测门控：**未通过**（早期近随机，clean10 普遍 0）。本扩展验证定位为健康基准建模/晚段检测的应用探索与全面表征，**非早期检测验证**。DS02 clean10=0 / DS04 机龄混淆已知（t10）。独立验证 HOLD 的早期检测标的仍未满足；健康基准/晚段成果如实正面。

## 6. 交付（/root/autodl-tmp/indep_validation_1224）
- 54 逐点残差（residuals/，27 c2+27 E8，形状 (va+te,5) 有限，SHA256 校验）；c2 权重 weights_c2/；E8 权重在 e8_1224/{f}.e8_{seed}.pt（引用，含 .config/.train/.sha256.json）。
- 指标：indep_unit.csv（逐种子×机组）/ indep_methods.csv（等权汇总）/ indep_age_unit.csv（机龄负对照）。
- PREREGISTRATION.md / config_snapshot.json / inventory.csv / SHA256SUMS.txt / failed_tasks.csv（空）/ progress.log / 数据准备与训练日志（prep.log/c2_gpu*.log/e8_orch.log/e8_logs/）。
- 脚本：t11_prep.py / t11_fix_meta.py / t11_eval.py / t11_archive.py / mc_train.py(queue3) / e8_train_indep.py / t11_e8_orch.py / t11_e8_extra.py。
- 数据基础：dyn_1360226/{f}.npz,meta,static；e8_1224/{f}.Yseq,e8stats；verify_4330039/{f}.range；multichannel_1224/{f}.F,sensor_stats,proxy；role_pilot_0040422/{f}.json（9 子集）。

## 7. 复现性/诚信
固定预注册协议，严禁据独立结果反向调参/调阈值/改结构。失败留证不补造（本次 0 失败）。label 构建器经 DS04 逐位验证。float32 归一化精度修正后 meta selfcheck=0.0。E8 全微调 8100 步忠实原方案。