# S30　复算顺序与审计记录

## 完成情况

两张 Tesla V100 16 GB 分担三批共 48 组拟合，种子为 42、123、789。每个种子独立训练附加参数，后期按三个种子输出平均。基座全程冻结，随机基座属于对照。原数据、时间索引、权重与逐点输出保留在研究环境，只提交代码、文字、聚合表和基于聚合表生成的图。

| 批次 | 结构数 × 种子 | 每次更新步数 | 批大小 | AdamW 学习率 | 权重衰减 |
|---|---:|---:|---:|---:|---:|
| [历史响应斜率与对照](fit30.py) | 7 × 3 | 600 | 128 | 0.001 | 0.02 |
| [动态差分与对照](extra30.py) | 5 × 3 | 480 | 192 | 0.00065 | 0.03 |
| [实发与恒定功率路径对照](joint30.py) | 4 × 3 | 500 | 192 | 0.0006 | 0.03 |

两卡日志中 fit、probe、extra、second、joint、timeline 各有两份完成记录。已核对 48 份新增权重。主试验前固定的 [principle.md](principle.md) 和 [protocol.md](protocol.md) 再次通过原校验清单。追加试验按形成顺序见 [addition.md](addition.md)、[validity.md](validity.md)、[seconds.md](seconds.md)、[timeline.md](timeline.md) 和 [factor.md](factor.md)。风险复核、交叉替换与首日分层均为探索性分析。

## 环境和材料

训练环境使用 PyTorch 2.7.1+cu126、NumPy 2.3.5、SciPy 1.18.1、pandas 2.3.3。实验目录需已有模型和下列依赖，不可仅凭聚合表重建温度序列。

- [S21](../S21/README.md) 提供运行段、温标、三个条件的编码、原严格投影和受限更新权重、回放起点与原始汇总。训练前从已有分钟级缓存、可用性标记与端点重建并逐项比对，复核秒级对齐。首日指进入可用序列的前 48 个连续半小时，不代表开机时刻。
- [S26](../S26/README.md) 提供与半小时同一时间轴的 35,671 个秒级窗口及原回归组合。调用 S22 与 S23 的预处理和原模型代码。抽取变负荷窗口使用响应期实发功率，定位是在该半小时完成后进行。该评估属于事后响应核验，不能将结果解释为未来功率未知时的预测精度。
- 使用 S18 标记的一个实测变化时刻和分钟表的字段顺序核对八支温度、转速、功率和压力。保存的输出不包含绝对时间或原始序列。
- 两条秒级路径都调用同一原生功率设置。S23 的旧恒功率路径还改变了组注意力系数，第一次一致性检查发现差异后中止该项提取并修正，仅复查对应输入。正式缓存不沿用旧恒功率结果。实发功率预测与 S26 最大差约 0.0000072 ℃。

## 已有环境的执行次序

已有结果无需重新训练。以下用于需要追溯原计算的情况。从研究目录执行，依赖原环境脚本和原有校验清单。两卡入口带排他锁和占用检查，训练文件命中校验时复用。若校验失败应先找出版本差异，不能直接覆盖。

```bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s30_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s28_codex:$PWD/reports/s26_codex:$PWD/reports/s21_codex:$PWD/reports/s24_codex:$PWD/reports/s23_codex:$PWD/reports/s22_codex:$PWD/reports/s10_codex:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c runs/s30_codex/plan.sha256
"$tp" "$d/base30.py"
for part in fit probe extra
do
  bash "$d/both30.sh" "$part"
done
"$tp" "$d/evaluate30.py"
"$tp" "$d/valid30.py"
bash "$d/both30.sh" second
bash "$d/both30.sh" joint
"$tp" "$d/paired30.py"
bash "$d/both30.sh" timeline
"$tp" "$d/timeline_eval30.py"
"$tp" "$d/risk30.py"
"$tp" "$d/factor30.py"
```

[verify30.py](verify30.py) 仅需 NumPy 与 pandas 即可核对 41 张聚合表。[figure30.py](figure30.py) 另需 Matplotlib 和中文字体。两者可直接在本目录运行。

## 验证项与数字含义

1. [cohort.csv](cohort.csv) 对照重建条件、温标、时间间隔和组别。75 个运行段没有跨期复用。训练按段等权抽样，校准门限按校准端点合并计算，后期指标先按段平均再汇总。不同统计口径分别保留。
2. [probe30.py](probe30.py) 对主模型的每个种子抽查 3,970 个端点，直接修改原末层前馈的实际输入，并用双精度线性方程求解核对批量计算。最大重建差小于 0.000002 ℃。按 2 ℃ 平台、线性变化、当前单点和撤除分别核对。额外差分模型使用共享冻结的末层计算，此项抽查不代表全部变体。
3. [sequential.csv](sequential.csv) 核对 11 种方法在 23,820 个校准及后期端点的递推与回放。按原始历史和修改后历史分别递推，确认差异均为零。[timeline0.csv](timeline0.csv) 与 [timeline1.csv](timeline1.csv) 对正负两个方向各重算 4,320 个形成期窗口，平台期逐窗核对输入不变性，并各抽查 135 个窗口的数值差。
4. [performance.csv](performance.csv) 中 mae 是原记录的平均绝对残差，increment 是相邻残差之差的平均绝对值。后者也等于观测增量与参考增量之差的平均绝对值。原记录可能包含异常。误差较小亦可能来自过度适应。
5. [responses.csv](responses.csv) 的 end、plateau、both 与 reverse 依次表示平台末端保留比例、按方向平均的新增确认端点占比、正负两次回放在同一端点均能新增正确确认的占比，以及撤除后至少一次新增反向确认的轨迹比例。进入评分的端点均保留在分母。持续偏移是在同一记录副本上回放，不能当作独立故障。
6. [risk.csv](risk.csv) 中 endpoints 是连续已确认端点数。首次确认本身已要求相邻两点同向，连续 6 个确认端点并非仅 6 个原始温度点超限。quiet_new 要求原记录整个阶段无任何确认且注入后产生指定连续确认，totalquiet_new 还要求此前阶段安静。前述指标仍以全部试验为分母，并非对安静子集再归一。
7. [comparison.csv](comparison.csv) 和 [factor_effect.csv](factor_effect.csv) 的差值按前者减对照，以运行段配对重抽样 5,000 次取 2.5% 和 97.5% 分位数。训练和门限没有在重抽样内重新估计，未做多重比较校正。相同运行段和机组内相关性、反复使用后期数据均限制推断。
