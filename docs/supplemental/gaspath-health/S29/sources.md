# S29　从机理到验证的依据

下面以原文件的 PDF 页序定位，从封面算第 1 页。文献支持推理所需的物理关系和方法先例。试验使用的时间尺度、门限和效果数值均从本研究的假设或计算得到。

## 轴系、气路与测温

1. Chapman 等，[Practical Techniques for Modeling Gas Turbine Engine Performance](https://ntrs.nasa.gov/citations/20170000884)，PDF 第 8 至 9 页及第 12 页式（15）。核对部件特性图、净转矩和转速变化。[S28 信号核对](../S28/sources.md)列出本机两根轴、动力涡轮出口八支总温和压气机出口压力的仪表口径。发电机有功功率是闭环运行结果。未用供气体积流量代替动力涡轮燃气质量流量。
2. J. L. Kratz，[Incorporating Thermal Effects Into the Toolbox for the Modeling and Analysis of Thermodynamic Systems (T-MATS)](https://ntrs.nasa.gov/citations/20260007304)，NASA/TM-20260007304。PDF 第 5 至 8 页式（1）至（3）讨论金属结构与气流的热交换和热状态，第 11 页式（4）和（5）涉及引气与部件功。气路和结构的温度历史都可能改变瞬态响应。该报告不能给出本机的时间常数。
3. G. E. Glawe、R. Holanda 和 L. N. Krause，[Recovery and Radiation Corrections and Time Constants of Several Sizes of Shielded and Unshielded Thermocouple Probes for Measuring Gas Temperature](https://ntrs.nasa.gov/citations/19780007520)，NASA TP 1099。PDF 第 13 至 14、17、22 页及图 13。探头结构、流动和热交换会影响响应及测温误差。此处借用测温动态的一阶近似，未核定企业八支仪表的具体结构和参数。一次事件的观测时差不等于纯运输延迟。

## 基准与监测

4. J. B. Armstrong 和 D. L. Simon，[Constructing an Efficient Self-Tuning Aircraft Engine Model for Control and Health Management Applications](https://ntrs.nasa.gov/citations/20130001700)，NASA/TM-2012-217806。PDF 第 9 至 10 页和第 16 页将状态、健康参数与测量输出区分，说明模型可随已观测信息调整。文中性能参数具有模型约束。本研究用测量关系核查偏离，不能将神经网络状态直接赋予效率或流通能力的物理含义。
5. D. L. Simon 和 A. W. Rinehart，[A Model-Based Anomaly Detection Approach for Analyzing Streaming Aircraft Engine Measurement Data](https://ntrs.nasa.gov/citations/20140010036)，ASME GT2014-27172。PDF 第 4 页、第 8 至 10 页。用传感器观测与模型预测的残差构造加权平方和，结合试验运行讨论瞬态偏差和标定条件。第 10 页说明其中反映性能衰退的调节参数在该试验中置零。该工作支持残差监测的基本路径，不能说明任何持续偏差都来自退化。
6. A. W. Rinehart 和 D. L. Simon，[An Integrated Architecture for Aircraft Engine Performance Monitoring and Fault Diagnostics: Engine Test Results](https://ntrs.nasa.gov/citations/20150000899)，NASA/TM-2015-218448。PDF 第 15 页讨论瞬态时的误分类。本研究据此单列强弱调节及背景报警。航空发动机案例不提供本机的控制逻辑或告警规定。
7. D. L. Simon 和 A. W. Rinehart，[Sensor Selection for Aircraft Engine Performance Estimation and Gas Path Fault Diagnostics](https://ntrs.nasa.gov/citations/20160001158)，PDF 第 5 至 8、10、16 至 18 页。估计和诊断的优化目标不同。增加同期机械观测以后，需要分别量化响应误差和偏移保留能力。

## 时序模型与推导边界

8. [Chronos-2](https://arxiv.org/abs/2510.15821v1)，PDF 第 4 至 6 页，结合本地模型实际编码块核对时间注意力、组注意力及输出分块。新分支只改动末层均温表示的副本，读取输出只到当前分块结束。未改动原有注意力矩阵。
9. [ETSformer](https://arxiv.org/abs/2202.01381v2)，PDF 第 6 至 7 页。多头指数平滑已有先例。指数记忆尺度和状态查询的存在都不足以构成理论原创性。需依靠实际信息约束和等条件消融评价具体结构。

本轮对第 2 至 6 项核对了原报告。其余沿用[上轮检索记录](../S28/sources.md)，燃机结构另见[教材查阅笔记](../S25/theory.md)。[两个读出块的偏移临界值](principle.md)和[区间相容条件](resolution.md)由本文给定的观测方程直接推导。没有把它们归于这些文献，也不把已有的区间相交原理当作新定理。
