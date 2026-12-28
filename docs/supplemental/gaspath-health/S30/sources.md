# S30　动态适应与健康参照的依据

页码按 PDF 从封面开始计数。下列四份 NASA 技术报告本轮查阅了原件。航空发动机与本机的控制方式、部件和传感器配置不同，借用的是状态估计和气路诊断原理。

1. Donald L. Simon. [An Integrated Architecture for On-Board Aircraft Engine Performance Trend Monitoring and Gas Path Fault Diagnostics](https://ntrs.nasa.gov/citations/20100024368). NASA/TM-2010-216358, 2010. 第 11 至 13 页区分实时自适应模型和定期更新的性能基准。第 16 至 17 页，尤其图 9(d)，展示随时间演化的变化可能被周期性更新吸收。这一反例直接支持研究持续偏移的保留，双模型本身已有先例。
2. Jeffrey B. Armstrong, Donald L. Simon. [Implementation of an Integrated On-Board Aircraft Engine Diagnostic Architecture](https://ntrs.nasa.gov/citations/20120007104). NASA/TM-2012-217279, 2012. 第 9 至 10 页说明基准模型如何按运行范围存取调节参数。相近条件下作比较有物理依据，不能由此认定相同实发功率代表相同热状态，也不能解释为应按班次重置健康水平。
3. Dan Simon, Donald L. Simon. [Aircraft Turbofan Engine Health Estimation Using Constrained Kalman Filtering](https://ntrs.nasa.gov/citations/20030068293). NASA/TM-2003-212528, 2003. 第 5 页讨论将物理先验写成状态约束。本文约束对象为温度历史对参照值的影响，不能引用该报告证明本文的投影界，亦未将滤波器的部件健康参数等同于排温偏差。
4. Takahisa Kobayashi, Donald L. Simon. [Evaluation of an Enhanced Bank of Kalman Filters for In-Flight Aircraft Engine Sensor Fault Diagnostics](https://ntrs.nasa.gov/citations/20040110846). NASA/TM-2004-213203, 2004. 第 5 至 9 页及第 12 页涉及部件变化、模型失配和传感器偏差的区分困难。用于说明为何需要保留测点分布、轴系响应及压力证据，不能单独依据残差给出故障原因。

## 其他依据

- [S28 测点与物理量核对](../S28/sources.md)和[S29 机理出处](../S29/sources.md)提供本机信号口径和原报告页码。[Chapman 等](https://ntrs.nasa.gov/citations/20170000884)第 12 页式（15）说明净转矩与轴转速变化的关系。[Kratz](https://ntrs.nasa.gov/citations/20260007304)第 5 至 8 页说明金属与气流的热交换，第 11 页涉及引气和部件功。[Glawe 等](https://ntrs.nasa.gov/citations/19780007520)图 13 说明测温动态受探头和流动影响。未将本轮记忆尺度解释为设备实测时间常数。
- [Chronos-2](https://arxiv.org/abs/2510.15821v1)第 4 至 6 页与[本机主干调用](block30.py)对应。时间注意力与组注意力沿用原计算。本轮改变末块组交互后的前馈输入与历史残差的读写路径。对照包括同一编码器不写回、轻量网络和随机编码器。
- [S21B](../S21/bounded.md)已有趋势投影和后缀和绝对值约束。[本轮推导](principle.md)将限制改为包含零的后缀和全距，明确一次形成及撤除的上界。[多次扰动](validity.md)另需控制绝对权重和。投影原理、岭回归、双模型和差分运算本身均不主张首创。
