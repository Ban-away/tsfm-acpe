# 燃机气路健康监测的原理与阅读索引

优先读 Walsh 和 Fletcher 第 1 章的发电应用，再读 Chapman 等关于进气、压气机和轴系的建模，最后对照 Ganguli 的估计与诊断框架。这样可以先理清负荷与气路测点的联系，再判断数据能支持哪一层结论。

## 一　Gas Turbine Theory 第七版

按书名和版次，最可能对应 H. I. H. Saravanamuttoo、G. F. C. Rogers、H. Cohen、P. V. Straznicky 和 A. C. Nix 合著的 Gas Turbine Theory，第 7 版，Pearson。出版社列出 2017 年发行，版权年为 2018。纸书 ISBN 9781292093093，电子版 ISBN 9781292093130。

- [Pearson 书目、目录与授权电子版入口](https://www.pearson.com/en-gb/subject-catalog/p/gas-turbine-theory/P200000005323/9781292093130)
- [西北工业大学图书馆检索入口](https://opac.nwpu.edu.cn/)。本次访问提示需校园网或学校 VPN，未确认该版馆藏权限。

目前只核到英文版书目和章节目录，未取得可直接阅读的第七版全文，也未核定同版中文译本。下面为阅读路线，不能作为已读正文的引文依据。先读第 2 章轴功循环，结合第 5 至第 7 章辨别压气机、燃烧室及涡轮的功能。再读第 9 和第 10 章性能预测，查清变负荷下共同工作点如何确定。第 3 章专门讨论航空推进循环，引用时应交代动力输出方式的区别。

## 二　Gas Turbine Performance

P. P. Walsh 与 P. Fletcher，第 2 版，Wiley，2004，ISBN 9780632064342。已取得出版社第 1 章 Gas Turbine Engine Applications，书内第 9 至 60 页，共 52 页。[出版社样章](https://catalogimages.wiley.com/images/db/pdf/9780632064342.excerpt.pdf)　[章节 DOI](https://doi.org/10.1002/9780470774533.ch1)

重点看书内第 11 页第 1.2.2 节，结合第 1.2.3 节辨别运行方式。发电应用中，若转速受电网频率或调速系统约束，功率变化可以主要通过转矩变化实现。自由动力涡轮和燃气发生器各自有轴功平衡，必须先确定哪一根轴与发电机相连。实发有功功率可以描述当前负荷，不能直接充当燃气发生器轴的净功率。文献说明一种可能的机理，本站是否并网、传动比和实际控制律仍需运行方式记录及设备资料证实。

## 三　Urban 的气路分析论文

L. A. Urban. Gas Path Analysis Applied to Turbine Engine Condition Monitoring. Journal of Aircraft, 1973, 10(7), 400–406. [期刊 DOI](https://doi.org/10.2514/3.60240)　[OpenAlex 题录与摘要数据](https://api.openalex.org/works/https://doi.org/10.2514/3.60240)

本次核对了期刊元数据和索引摘要，未获得期刊全文。摘要把发动机可测参数视作因变量，讨论部件性能变化如何影响这些观测量，以及据此隔离单故障或多故障的可能性。论文中的具体算法、系数及案例数值仍需查原文。1972 年同名会议版本的 [DOI](https://doi.org/10.2514/6.1972-1082) 与期刊版不同。

对本课题，先估计给定负荷和进气条件下应有的响应，再监测观测偏差。若要进一步声称压气机效率或涡轮通流能力发生变化，还需经验证的部件模型、影响系数和可辨识性分析。排温测量通道受到的人工偏移没有模拟部件参数改变后的闭环联动。

## 四　Gas Turbine Diagnostics: Signal Processing and Fault Isolation

Ranjan Ganguli，CRC Press。DOI 元数据列出 2012 年 12 月 13 日出版，版权页为 2013 年。出版社纸本 ISBN 9781466502727，纸本 252 页与电子版 251 页应按所引版本区分。[出版记录](https://doi.org/10.1201/b13979)　[出版社 38 页试读](https://api.taylorfrancis.com/content/books/mono/download?identifierName=doi&identifierValue=10.1201%2Fb13979&type=previewpdf)

试读含前置页、第 1 章正文第 1 至 18 页和部分参考文献。以下页码均指书内页码。

| 位置 | 阅读目的 | 对监测方案的约束 |
|---|---|---|
| 第 5 页图 1.1 | 区分测量处理、状态估计和诊断步骤 | 单独报告响应重建误差与偏移确认能力 |
| 第 8 页式 1.4 | 分析中值滤波对阶跃和斜坡的影响 | 在线计算只用当前和过去观测。居中滤波需要未来样本 |
| 第 9 至 10 页第 1.6 节 | 理解测量方程、误差协方差及加权估计 | 可检验残差相关性对加权的影响。统计偏移方向没有部件影响系数的物理含义 |
| 第 14 至 17 页第 1.8 节 | 区别测量通道与部件异常 | 八支一致变化和单支相对变化分开评价。单支变化还可能包含真实热场变化 |

## 五　两篇可阅读全文的补充资料

1. J. W. Chapman, T. M. Lavelle, J. S. Litt. [Practical Techniques for Modeling Gas Turbine Engine Performance](https://ntrs.nasa.gov/citations/20170000884)，2017。PDF 第 8 至 9 页说明进气总参数和压气机特性，第 12 页式 15 解释轴系转矩与惯量的关系。入口温度测点可构造近似折合转速，过滤间压力不能直接当作压气机进口总压。
2. D. L. Simon, R. Thomas, K. M. Dunlap. [Considerations for the Extension of Gas Path Analysis to Electrified Aircraft Propulsion Systems](https://ntrs.nasa.gov/citations/20210018537)，NASA/TM-20210018537，2021。PDF 第 8 至 9 页第 2 节讨论影响矩阵与欠定问题，第 11 至 12 页讨论外部功率交换及子系统耦合。可借鉴边界变量的分析方法，电推进系统拓扑和系数不能直接移植到发电燃机。
