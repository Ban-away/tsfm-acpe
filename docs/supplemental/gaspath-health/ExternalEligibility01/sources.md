# 外部来源的标签资格

按报告日能读取的作者数据、发布目录、论文与本地台账核查。目录筛选涉及 DataCite、Zenodo、Mendeley Data、OpenAlex、Crossref、UCI 与 Kaggle。检索以 gas turbine、engine gas path、fouling、wash、maintenance、borescope、fault、failure、diagnosis、real、field 和各数据标识为主。未覆盖全部专有系统，未将搜索无命中解释为不存在。下表区分已核原件和仅能按发布方说明筛除的来源。没有利用待评模型挑选来源。

## 保留的实测依据

| 来源与时标 | 独立性与接触情况 | 授权范围内可用的最小结论 |
|---|---|---|
| [MAPNA 低压涡轮排温](https://doi.org/10.17632/5mjg4yvt45.1)及[孔窥图像](https://doi.org/10.1016/j.dib.2024.110624) | 项目已有资料，本轮核到工作簿时间列与原文检查依据 | 有真实部件损伤的检查级证据。完整时间表比检查跨度短，不能独立标注分钟段 |
| [MAGNE](https://doi.org/10.5281/zenodo.25364071) | 本轮登记后取观测、维护和划分原件，日期整体平移，水洗仅到日 | 可做维护前后的方向核验。属于真实维护记录，未提供与每一事件对应的独立部件诊断，专家评定裕度不予采用 |

前者的检查结果可以在检查粒度使用。后者只有维护事件及响应观测，不能保留为健康或退化真值。两者均不能独立判定本机 480 秒窗口内是否真实异常，进入原协议评分的外部集为零。

## 其余线索的排除依据

| 来源 | 标签形成及领域差距 | 处置 |
|---|---|---|
| [UCI 551](https://doi.org/10.24432/C5WC95)、[UCI 994](https://doi.org/10.24432/C58S4T) | 前者为燃机小时排放，后者为微燃机电能，预测目标没有独立故障或检修确认 | 原台账已有。本次核字段，不评健康 |
| [三台发电机组](https://doi.org/10.5281/zenodo.22237139)、[独立发电机组](https://doi.org/10.17632/6w3vy3ybhg.2) | 前者满负荷小时数据，后者为实发功率和相关统计量，未取得气路部件确诊键 | 不能以负荷和运行时间代替健康状态 |
| [FuelFlex-LBOPred](https://doi.org/10.5281/zenodo.18628762) | 发布者说明为燃烧试验台 50 次贫熄试验，光学测量，可涉及真实受控事件 | 火焰失稳与在役部件退化不同，无本任务所需同步气路状态，未取模型结果 |
| [SPECTRA](https://www.kaggle.com/datasets/javierfalcondale/spectra-oil-and-gas-quantum-ready-gas-turbine-data) | 实际传感器背景上人为构造事件，发布方明确 synthetic | 不能由背景实测推出事件真实 |
| [Zhou 等](https://doi.org/10.1177/16878140211037767) | 论文明确说明健康量由自适应建模和热力气路诊断求得，以仿真试验评价 | 算法推算的健康参数不能确证真值 |
| [MUSE](https://doi.org/10.6084/m9.figshare.25808416.v1)、[N-CMAPSS](https://doi.org/10.3390/data6010005)、[AGTF30](https://doi.org/10.5281/zenodo.24294565) | 已接触的机理仿真。即使采用实际飞行工况，部件变化和相应信号仍由模型产生 | 限机理试验，航空发动机与工业发电燃机不能互换，未重算 |
| [Turbofan Sensor-FDI-Bench](https://doi.org/10.5281/zenodo.20053482)、[Kaggle 1386 样本](https://www.kaggle.com/datasets/ziya07/gas-turbine-engine-fault-detection-dataset)、[反演诊断附件](https://doi.org/10.17632/g5k4dn7bcx.1) | 前者合成稳态，第二项明示仿真，第三项目录仅见仿真和文稿压缩包，缺可追溯现场凭证 | 不纳入实测集 |
| [航空发动机故障情景](https://doi.org/10.5281/zenodo.24133850)及[前版](https://doi.org/10.5281/zenodo.15856441) | 两版主压缩包校验标识相同。核对压缩包内 readme.txt，Timestamp 是序列步号，八项为变化量，label 仅说明为类别。没有交代现场处置、独立判定方法或绝对时标 | 来源未定，不能推断真实或仿真。未据类别做试验。说明文件 SHA-256 为 dfaaae99a7d6e84a899fa9f3ac808968134899680f89eb2e3f3afa3b00f2e8c6 |
| [数字热力模型资料](https://doi.org/10.17632/z8b3ktg4n3.1)、[数字孪生寿命预测](https://doi.org/10.21227/yn3d-pc76) | 未能从发布说明取得物理状态的独立判定记录和对时索引，前者目录仅见一份 PDF | 资格未确定，禁止按真实标签统计 |

资料是否包含某个诊断名称、是否用真实机组测量、目标状态能否从独立凭证核实是三个不同问题。发布者未说明时标或标签依据时，以未知登记。
