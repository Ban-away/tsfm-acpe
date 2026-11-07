# ADR-0012：MetaRef 实现路径——协变量模式默认，结构手术模式停放

- 状态：已采纳（2026-10-28）
- 背景：§2 表述 MetaRef 为"patch 嵌入 3P→4P 结构手术"。复查实现可行性发现：该手术需改 Chronos-2
  preprocess（在归一化后、patch 前追加第 4 元通道）+ 扩展 input_patch_embedding——集成深度高于预期，
  且本地无权重无法验证集成正确性，违反复杂度预算纪律。
- 决定：
  1. **默认协变量模式**（非侵入、立即可跑）：ν（参考条件化统计序列）作为 past-only 协变量经
     `pipe.predict_quantiles` 原生协变量接口注入；零输入手术、零 preprocess 改动。信息位与 3P→4P 等价
     （归一化免疫的参考条件化水平信息），载体不同（协变量 vs 元通道）。
  2. **结构手术模式停放**：`training/metaref.py::expand_input_linears`（3P→4P 零初始化扩展）已实现并测试
     （test_metaref.py::test_expand_zero_init_equivalence）；启用条件=协变量模式 M1a 已 ≥ ν-only 且仍欲
     强化"结构层贡献"叙事时，再接入 preprocess patch 构造（服务器集成）。
  3. **RefGroup 简化**：真正 RefGroup（检索健康窗作独立 group attention 组成员，需自定义 group_ids 走
     `model.encode`）停放；M1Wrapper 以"检索健康窗统计摘要并入 ν 协变量"近似其信息位。
- 影响：`branches/m1_model.py`（协变量模式 M1Wrapper）、configs（m1/t1/nu_only/m0）、run.py M1 路径
  （z'→zl 槽、ν→scores_det 槽、决策层零改动）、实验手册 E2a（T1a=协变量无参=纯评测非训练 run）。
- 与 ADR-0011 关系：修复 1（夸张斜坡课程）仍必做；修复 2（辅助头）开关规则不变（预检基于协变量模式 ckpt-a）。
