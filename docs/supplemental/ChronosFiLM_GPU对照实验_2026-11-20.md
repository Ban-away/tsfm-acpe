# Chronos-FiLM 同协议 GPU 对照实验（2026-11-20）

## 1. 实验设置

- GPU：AutoDL RTX 3090，训练期间已核验 GPU 利用率和显存占用；
- 模型：Chronos-2 编码器全量微调 + 变分响应头 + 可选 FiLM 条件调制；
- 输出：与 ARX 一致的一步动态响应预测，不把重构任务与预测任务混用；
- 评价：锚定自由递推、每序列正常段校准、异常类型与 ARX 一致；
- 结果：UCI-MGT 使用 stride=5 评测，Independent 使用 stride=1；三组种子42/123/456用于Independent，UCI-MGT先验证42种子。

## 2. UCI-MGT 结果

| 模型 | 中位AUC | 中位PR-AUC | 最高FPR | 中位召回 |
|---|---:|---:|---:|---:|
| Chronos-FiLM | 0.5447 | 0.3793 | 23.82% | 0.0292 |
| Chronos无FiLM | 0.5431 | 0.3800 | 12.29% | 0.0309 |
| ARX（已有正式结果） | **0.8783** | **0.7675** | **1.76%** | 0.4048 |

**判定**：UCI-MGT 上当前 Chronos 动态预测头整体不适用，FiLM 不是唯一失效因素；ARX 明显更优，不追加该任务的深度模型训练。

## 3. Independent 结果（3组种子）

| 模型 | 平均中位AUC | AUC标准差 | 平均PR-AUC | 最高FPR |
|---|---:|---:|---:|---:|
| Chronos-FiLM | **0.9608** | 0.0100 | **0.8583** | **2.0%** |
| Chronos无FiLM | 0.8348 | 0.0586 | 0.4573 | 25.5% |
| ARX（已有正式结果） | 0.9628 | — | 0.9055 | 1.45% |

FiLM 相对无 FiLM 的 AUC 提升约 **0.126**，与 ARX 的 0.9628 接近。说明在该多参数真实运行数据上，Chronos-FiLM 能形成有效条件响应，且条件调制确实带来增益。

## 4. 论文可用结论与限制

- 可以保留 Chronos-FiLM 作为核心方法，但必须同时呈现 ARX 和无 FiLM 对照；
- Independent 的结果支持条件化动态响应建模，UCI-MGT 的结果不支持；
- 两组数据的差异说明 FiLM 的适用性依赖数据结构、驱动变量和预测形式，不能写成普遍有效或跨数据集无条件泛化；
- Independent 结果来自真实正常数据上的合成异常，不等同于真实故障检出率；
- 当前结果不构成完整启停周期、真实故障标签或前后机匣振动验证。

## 5. 结果文件

- 服务器：`/root/autodl-tmp/logs_results/ChronosFiLM_dynamic/`
- 脚本：`experiments/supplement/ChronosFiLM/run_chronos_film_dynamic.py`
- 本地结果：`chronos_film_results/`
- 模型检查点已保存，不纳入 Gitee 大文件同步。
