# 变工况识别与过渡阶段异常检测：业界方法调研与 Chronos-FRD 映射

- 日期：2026-11-12
- 触发问题（用户原文要点）：
  1. 混合工况与工况过渡阶段如何**准确识别**？
  2. 识别出来后如何判断有无异常而**不误判/不漏判**？
  3. 业界有什么方法？时序数据有什么处理方案？
  4. 变工况识别和**边界裁定**如何准确实现？
- 关键前提（用户强调）：工况转变是**连续过程**（并网、升速、升温都需要一段时间完成），不是单点跳变。任何"只做转变点识别"的方案都是不完整的。
- 信息来源：ArXiv 检索（cs.LG，2026-10/2026-11 最新 + 经典）、SmartLib 文献库中英文检索（本次消耗 4 次检索配额）、我们 F2a/T1/T2/T3/verify0 系列实测证据。

---

## 0. 一页速览

**业界共识（三段式主线）：先分桶 → 桶内归一 → 过渡单列。**

| 环节 | 业界主流做法 | 我们的现状 | 差距 |
|---|---|---|---|
| 工况识别 | 条件网格离散化 / 聚类 / HMM / 工况分类器 | FD00x 6 档离散化（round(0,2,0)）、DS02 alt×Mach 3×3 格 | 有硬边界，无软归属 |
| 桶内判定 | per-regime 归一化 + 条件生成模型（CVAE/cINN）+ 条件化阈值 | **格内归一化探针已实证**（PCA pooled 0.506→0.896，仅冻结检测器）；FiLM≈隐式条件归一 | 微调协议下不迁移（fd004 负），需按数据集分报 |
| 过渡/混合窗 | 缓冲带单列 / 参考轨迹带 / 软归属 / in-context 参考 | 混合窗已核验**不是**误报源（F2a）；过渡期无专门处理 | **主缺口** |
| 边界裁定 | 软边界 + 缓冲带 + 滞回 + 稳态确认检验 | 硬格边界；A 臂 sd=0 教训（边界×离散化伪影） | 需三区制 |

**结论**：我们不需要推翻现有 Chronos-FRD 框架，需要的是三个增量——
① **过渡窗三分类 + 三区制裁定**（T-W1/T-W4）；② **连续条件软归属**（T-W2，替代硬格）；③ **参考条件化检测**（T-W3，借 Anlu 思路用同格他机正常窗作参考）。

---

## 1. 问题定义：三类窗口与四类失效模式

### 1.1 三类窗口谱系（准确区分是后续一切的前提）

- **纯工况窗**：窗内样本全部落在同一条件格。DS02 占 94.8–95.2%，FD00x 占 **0%**（每 30 窗含 5–6 种工况）。
- **混合工况窗**：窗内跨格，但各格都是**稳态**（机组已并网稳定运行，只是工况随机切换，如 FD002/FD004 setting 逐周期跳变）。
- **过渡阶段窗**：机组**物理上处于状态连续变化中**（并网过程、升速、升温、加/卸载斜坡）。此时条件向量本身在漂移，且**不存在对应的"稳态正常模板"**——即使机组健康，它的读数也和任何纯格不同。这是用户指出的核心：过渡 ≠ 混合，混合是"跳变采样"，过渡是"连续演化"。

### 1.2 变工况下异常检测的四类失效模式（文献与我们实测的交叉印证）

| 失效模式 | 机理 | 我们的证据 |
|---|---|---|
| F1 误报：工况差异被当成异常 | 全局归一化下，高工况格的正常读数远离全局均值 | DS02 全局 PCA pooled AUC 0.506（≈随机）→ 格内 0.896 |
| F2 漏报：阈值被工况方差撑大 | 全局阈值需覆盖所有工况 → 阈值虚高 → 早期弱异常漏掉 | fd002 探针监督 LR 0.537→0.977（+0.44） |
| F3 过渡期必然误报 | 过渡读数不在任何稳态格内，重构/马氏都超阈 | C 臂（去工况依赖）反而最差 0.6581 的镜像逻辑：丢判别信息与"过渡=异常"是同一枚硬币两面 |
| F4 稀有工况漏检/偏置 | 检测器被多数格主导，稀有格拟合不足 | DS02 混合窗仅 5.2%；Rarity-Gated Context Conditioning（arXiv 2606.13311）专门研究此问题 |

---

## 2. 业界方法谱系 A：变工况 / 过渡阶段如何准确识别

### A1 条件网格离散化（我们已用；工业界最常用）
- 用可控条件量（负荷、转速、进口导叶开度、高度/马赫）直接分格。GE 电力资产监测（arXiv 1701.07500）即按运行点分桶建立基准。
- **关键坑（我们已踩过并解决）**：原始 setting 三元组因浮点抖动逐行不同，必须按物理精度离散化（FD00x `round(s1,0),round(s2,2),round(s3,0)`→6 档）。
- 边界裁定问题：硬边界对格间样本（缝上样本）归属歧义 → 见 §4。

### A2 密度/聚类模型 + 软归属
- GMM / k-means / DP-means 对条件向量聚类，输出 **posterior 概率**而非 one-hot 格 id：`p(cell|w_t) = Σ_k π_k N(w_t; μ_k, Σ_k) δ(k∈cell)`。
- 优点：天然解决边界裁定（软分配）、过渡期给出"两个格各 50%"的中间态描述。
- 这是我们 T-W2 的直接依据：把 DS02/FD00x 的硬格换成格心高斯混合软归属，逐 timestep 归一化权重按 posterior 加权。

### A3 HMM / 切换状态空间模型（regime-switching）
- 把工况当作隐状态，观测由条件向量驱动；Viterbi/前向后验给出**逐 timestep 的 regime 概率与转移时刻置信度**。
- 对过渡阶段的独特价值：HMM 的转移概率天然建模"连续过程"——从格 A 滑到格 B 期间，后验是连续混合序列，而不是一次跳变。业界燃机/航发健康监测中 HMM-GMM 是经典 baseline（NASA C-MAPSS 系列文献常用）。
- 成本：仅用条件向量 W（4 维/3 维），训练极轻，**纯 CPU 任务**。

### A4 变点检测（Change-Point Detection, CPD）——用于"过渡开始/结束"的裁定
- 经典：CUSUM、PELT、Bayesian Online CPD（BOCPD，输出 run-length 分布，天然在线）。
- 最新检索命中：
  - **SNSeg 自归一化分割**（arXiv 2404.07451，R 包 + 理论）：对相依时序分段，不需要分布假设，适合做多段稳态分割。
  - **Copula Entropy 两样本检验**（arXiv 2403.07892）：检验相邻两段是否同分布，可做**稳态确认**（§4 的驻留判据）。
  - **相关性感知 GNN-CPD**（arXiv 2004.11934）：多变量变量间依赖结构突变检测——与 GSLAD（arXiv 2609.15483）呼应：**早期故障往往先改变变量间结构而非单通道幅值**，过渡期检测器应同时监控"幅值残差"与"结构距离"两类量。
- 定位：CPD 管"过渡窗口的时间边界"，工况格管"过渡窗口的空间归属"，两者正交互补。

### A5 慢特征分析（SFA）+ 时序关联规则（中文文献，过渡过程识别）
- 文献库命中（中文）：《长短滑窗慢特征分析与时序关联规则挖掘的过渡过程识别》——用慢特征分析提取"变化最慢的量"（即工况状态量），长短双滑窗区分"慢漂移（工况过渡）"与"快波动（噪声/故障）"。
- 与我们的 T3 教训一致：T3 否证了"过渡占比"剂量变量，改为"接缝梯度"。SFA 本质上就是找连续缓变的低维状态轨迹，可提炼成 T-W4 的过渡轨迹特征。

### A6 阶次域 / 物理归一（旋转机械方向）
- 文献库命中：《A novel Order-domain rotating machinery anomaly detection towards non-stationary operating conditions》——转速变化时把时域信号重采样到阶次域（角度域），先消去转速这个"合法变化"，再在阶次域做检测。
- 对应我们的"合法变化先剥离"原则：工况引起的合法变化（归一化/阶次重采样）必须先于异常判定处理，否则 F1/F2 失效。我们的格内归一化正是这个思想的条件统计版。

### A7 监督式工况识别（有 setting 标签时最省事）
- 我们 FD00x 直接用 setting 三元组离散化、DS02 直接用 W 向量分格，即属于此类——**比无监督聚类更准的前提是条件向量完整**。DS02 实测条件向量解释力已足够（探针 +0.44），无需引入 HMM 替代；HMM 的价值留给"无完整条件向量"的场景（如真实燃机 MAPNA LPT 数据只有 1 个温度通道）。

### A8 一体化框架（识别+过渡+检测三合一）
- 文献库命中：SCADA 数据上 operational regime identification + product transition detection + anomaly detection 三合一框架（工业泵系统）——其流水线 = 聚类工况 → 过渡段单列 → 每工况独立检测器。与我们 N 系列计划结构相同，佐证该架构是业界收敛形态。

---

## 3. 业界方法谱系 B：识别后如何判异常而不误判/漏判

### B1 per-regime 归一化 / 条件白化（我们已实证，主线第一层）
- 思想：对每个工况格，用**训练集（仅正常机组）**估计该格的 μ/σ，检测时逐 timestep 按归属格 z-score；异常 = 对格内基线的偏离，而非对全局基线的偏离。
- 我们 verify0 实测（唯一变量=归一化）：

| 检测器 | fd002 全局→格内 | fd004 全局→格内 |
|---|---|---|
| PCA 重构（pooled） | 0.506 → **0.896** | 0.496 → **0.889** |
| PCA 重构（eq） | 0.288 → **0.701** | 0.324 → **0.714** |
| 监督 LR | 0.537 → **0.977** | 0.536 → **0.974** |

- 防泄漏红线：μ/σ 只来自训练机组正常窗（我们已执行）；DS02 逐 timestep 格内 z-score 已落盘。
- **【重要限定，来自服务器 verify0_condnorm_transfer 实测（d619a4d）】**：格内归一化的巨大增益**只对冻结特征检测器成立**（无吸收条件偏移的机制）；对微调协议（Chronos-FRD，FiLM 已隐式吸收条件偏移）**不迁移**：fd002 G1 s42 +0.024/+0.051，fd004 G1 s42 **−0.050/−0.028 三项全负**；oracle 阈值同号排除校准伪影。且 3-seed 确认（3850378）：fd002 G5−G1 条件编码增益在格内归一化下坍缩（+0.0701→+0.0036），fd004 两臂在 cond 下均退化。**结论措辞：per-regime 归一化不是普适修复，须按数据集分报**。

### B2 条件生成/重构模型（主线第二层：让"正常模板"本身依赖条件）
- 文献库命中：**燃机 CVAE + self-attention 异常检测**（电厂燃机）、**条件可逆神经网络 cINN 在线监测 PEM 燃料电池**、双解耦网络（时变工况变速箱）。
- 思想：生成模型以条件向量为输入，重构"该条件下应有的正常读数"；残差 = 异常分数。与 B1 的区别：B1 是线性逐通道白化，B2 学习条件到正常形态的非线性映射，能处理"格内仍有连续变化"（正是过渡阶段）。
- **与我们 FiLM 的关系（论文定位措辞）**：FiLM 是隐式条件调制，实测回收约 88% 归一化损伤（微调 Δ+0.0508 vs 探针 Δ+0.4405）。微调模型已具备条件吸收机制，**显式条件归一化对它的增益有限且按数据集分报**（fd002 正、fd004 负）；显式条件生成（CVAE 式）是过渡阶段连续条件下的增强方向，而非通用增强。

### B3 上下文条件化判别：NCAD（arXiv 2107.07702，Amazon）
- 把上下文（工况变量、窗口位置、通道索引）编码后与特征拼接，用**注入合成异常 + 分类头**训练；评分 = 分类输出。
- 价值：提供了"条件信息直接进判别器"的标准范式，且从无监督到半监督平滑扩展；与我们 UnifiedHead 的多任务结构兼容。

### B4 参考条件化 / in-context 检测：Anlu（arXiv 2610.06180，2026-10，最前沿）
- 核心论点与用户问题逐字对应："一个模式是否异常，取决于被监测过程所处的运行工况；同一缺失事件在某工况是故障、在另一工况是常态，仅凭查询段本身无法判断。"
- 方法：**reference-conditioned detection**——给查询段配一段参考记录（定义了"当前期望的正常规则"），冻结的时序基础模型 + 参考记忆 + 零初始化门控适配器。
- 关键创新 **counterfactual supervision（反事实监督）**：一个查询配两个支持不同正常规则的参考，分别打标签；在两个标签分歧的位置，任何忽略参考的检测器都无法同时拟合两个目标 → 强迫模型真正使用参考（防"参考坍缩"捷径）。冻结 TSFM 上 VUS-PR 0.542→0.607；把参考替换为零则掉到 0.499，证明参考被真实使用。
- **对我们的直接可迁移点**：Chronos-2 本身有 in-context 能力。可用**同工况格、其他机组的正常窗**作为参考记录与查询窗一起输入，让"正常性"由参考定义而非由训练分布定义——这对 FD00x 这种每窗 5–6 工况的极端混合场景可能比格内归一化更自然（参考窗自带混合模式）。
- 防误判机制：参考与查询来自同一格 → 工况差异被参考"吸收"，残差只剩真正的异常。

### B5 稀有工况偏置与 Rarity Gate（arXiv 2606.13311）
- 问题：上下文分布极不均衡时，条件化检测器对常见工况过拟合、对稀有工况（恰是关键信息所在）失效。
- 对应我们：DS02 混合窗 5.2%、A 臂 sd=0.0000 的"合并边界×离散化伪影"——本质都是稀有格统计不稳定。
- 解法：对样本数 < n_min 的格，退化到**父级格**（上二档聚合）的统计量，并给该格分数乘以不确定性膨胀因子（如 t 分布替代正态）。我们 bin_edges 已有逐格计数，可直接实现。

### B6 条件化先验阈值 + FPR 预算（我们已有，附三条限定）
- per-cell P99/P95 阈值，仅由训练集正常窗定，先验冻结不选优——是我们的协议主线。
- 必须带的三限定（F2a 已证）：θ 是 transductive 样本内阈值；FPR_P 被压在 ≈1%；ΔFPR 相关性非因果。

### B7 过渡阶段专用判定（对应用户"连续过程"关切，业界三条路线）
1. **参考轨迹带 / 包络带（envelope band）**：用训练机组同型过渡过程（启停、加卸载）构造**随过渡进度变化的分位数包络带**；过渡期异常 = 偏离带而非偏离格中心。关键工程点：过渡轨迹需**时间对齐**（以并网指令/转速拐点为 t0，或用动态时间规整 DTW 对齐），否则带太宽失效。我们的"启停瞬态合成"数据集可直接充当过渡模板库。
2. **预测式检测（forecast-based）+ 物理模型**：过渡期不用重构基线，改用预测模型（或数字孪生/卡尔曼滤波）从条件指令预测下一时刻读数，监控一步预测残差。合法动态被指令输入吸收，指令-响应偏差才是异常。这是航发气路健康管理的经典做法（Kalman 残差），也与我们 Chronos 微调（天然时序预测底座）兼容。
3. **渐进阈值 / 过渡区独立 FPR 预算**：承认过渡区基线不确定性更大，给过渡区单独设定更宽的阈值带（如 P99.5）或单独的误报预算，避免过渡区误报拉爆整体 FPR；同时过渡区用更灵敏的结构变化指标（GSLAD/GNN-CPD 的变量间结构距离）补漏报。

### B8 多通道结构监控（补漏判的关键）
- GSLAD（arXiv 2609.15483，2026-09）：工业故障**先改变变量间结构**，单通道幅值尚正常。GSLAD 用原型正则图结构学习捕捉。
- 对我们的映射： Chronos-FRD 的 VAE 隐空间已隐式含结构信息；可在 UnifiedHead 增加"通道相关矩阵距离"辅助分支（低成本低风险），或在过渡区专测结构距离。

---

## 4. 边界裁定如何准确实现（用户第四问）

**推荐：三区制 + 滞回 + 稳态确认。**

```
             ┌─────────────┐   缓冲带(±Δ)   ┌─────────────┐
   条件轴     │   格 A 纯区  │◀─────────────▶│   格 B 纯区  │
             └─────────────┘               └─────────────┘
   归属概率    p_A ≥ 1-ε      ε/2 < p_A < 1-ε     p_A ≤ ε
   处理策略    B1 格内归一      T-W2 软归属加权     B7 过渡判定器
   阈值        格 A P99        加权混合阈值         过渡带 P99.5
```

1. **软归属替代硬边界**：对每 timestep 条件向量 w_t 计算对各格的隶属概率（GMM posterior 或对最近两格心的距离 softmax）。混合样本得到"0.6×格A + 0.4×格B"的加权统计量，从根上消除 A 臂 sd=0 那类边界离散化伪影。
2. **缓冲带单列**：隶属概率介于 (ε, 1−ε) 的 timestep 不强行归格，标记为缓冲样本，用两格统计量的加权混合或独立缓冲统计。缓冲带比例可监控（DS02 预计 5% 量级）。
3. **滞回（hysteresis）**：状态切换（A→过渡→B）的裁定用双门限 + 最短驻留时间，避免条件量在边界附近抖动导致状态来回翻转（工业 PLC 状态机的标准做法）。
4. **稳态确认检验**：判定"已进入格 B 稳态"需连续 n 窗（如 3 窗）通过两样本同分布检验（Copula Entropy two-sample test，arXiv 2403.07892）或自归一化检验（SNSeg 思想）；未确认前一律按过渡区处理。**宁可把过渡判长，不可把过渡判短**——过渡判短的代价是把合法动态当异常（F3 误报）或把异常藏进"过渡"豁免区（漏报）。
5. **时间维边界**：过渡的开始/结束用 A4 的 CPD（BOCPD run-length 或 CUSUM）裁定，与空间维（格归属）正交；两维都"出过渡"才返回纯区判定。

---

## 5. 映射到 Chronos-FRD：可执行增量（T-W 系列，不与 N1–N5 冲突）

| 编号 | 内容 | 依赖/成本 | 预期证据 |
|---|---|---|---|
| **T-W1** 过渡窗三分类 | 按接缝梯度（T3 修正后的剂量变量）+ CPD 把窗标为 纯/混合(稳态)/过渡，分层报告各臂 AUC/FPR | CPU，复用现有分数 npz | 若现框架在过渡窗 FPR 显著偏高 → 论文新增"过渡区专用处理"动机段 |
| **T-W2** 软归属探针 | FD00x 6 格心 + GMM 软归属，逐 timestep 加权 z-score 替代硬格，重跑 verify0 探针（仅冻结检测器层面） | CPU（探针级） | 软归属 vs 硬格 ΔAUC；直接回应"边界裁定"。**不预期改善微调协议**（d619a4d 已证微调不迁移） |
| **T-W3** in-context 参考 | 同格他机正常窗作参考 + 查询窗成对输入 Chronos-2 zero-shot/微调，参考条件化评分 | 单 GPU × 小成本 | 对标 Anlu 思路；FD00x 极端混合场景的替代路线 |
| **T-W4** 过渡参考带 | 用启停瞬态合成集构造 DTW 对齐分位包络带；过渡窗改判"对带残差" | CPU+少量 GPU | 直接回应"过渡是连续过程"；可作论文方法章第 4 节 |
| **T-W5** 反事实监督小试 | 训练时同一样本配两个不同格参考、标签分歧位置加权——验证是否提升条件利用率 | GPU 中成本 | 仅在 T-W3 有效后立项（预注册 kill criteria） |

**优先级**：T-W1（纯 CPU，先做）→ T-W2（CPU）→ T-W4（对应用户核心关切）→ T-W3 → T-W5。
**与 N1–N5 关系**：N1/N2（D/A 臂 cond seed 扩展）继续按队列跑；T-W1/T-W2 为 CPU 任务按"择机不抢占"原则插入。

---

## 6. 措辞红线

1. Anlu/NCAD/Rarity-Gated 等文献数字（如 VUS-PR 0.542→0.607）为**其论文自报值**，不同数据集不同协议，**禁止**与我们的分数直接比高度。
2. 燃机 CVAE、cINN、双解耦网络等文献库条目**仅读到标题级**，引用前必须先取原文核实方法细节（SmartLib 详情接口本次返回为空，需走 DOI/机构渠道）。
3. T-W 系列**未跑完前**不得在论文中写"本文方法可准确处理过渡阶段"；过渡参考带（T-W4）属新增方法，须独立消融。
4. 保持既有红线：FiLM 定位="隐式条件相关归一化，回收约 88% 归一化损伤"；不得写"显著优于物理修正"；ΔFPR 引用必带 transductive/FPR_P≈1%/非因果三限定。

---

## 7. 检索记录与文献清单

### 7.1 ArXiv（本调研核心引用）
- **2610.06180** Anlu: Enabling In-Context Time Series Anomaly Detection in Foundation Models via Counterfactual Supervision（2026-10）★已精读摘要+方法
- **2107.07702** NCAD: Neural Contextual Anomaly Detection for Time Series（2021，Amazon）
- **2606.13311** Rarity-Gated Context Conditioning for Offline Imitation Learning-Based Maritime Anomaly Detection（2026-06）
- **2609.15483** GSLAD: Prototype-Regularized Graph Structure Learning for MTS Anomaly Detection（2026-09）
- **2404.07451** SNSeg: Time Series Segmentation via Self-Normalization
- **2403.07892** Change Point Detection with Copula Entropy based Two-Sample Test
- **2004.11934** Correlation-aware Unsupervised Change-point Detection via GNN
- **1701.07500** Scalable Architecture for Anomaly Detection and Visualization in Power Generating Assets（GE，燃机/航发）
- **1908.09238** On Accurate and Reliable Anomaly Detection for Gas Turbine Combustors: A Deep Learning Approach
- **2310.15416** Nominality Score Conditioned Time Series Anomaly Detection by Point/Sequential Reconstruction

### 7.2 SmartLib 文献库（消耗 4 次检索配额，余 80 次）
- 《长短滑窗慢特征分析与时序关联规则挖掘的过渡过程识别》（中文，过渡过程识别）
- 《瞬态变工况下电厂燃气轮机气路故障诊断方法研究》（中文，与论文场景最贴近）
- A data-driven multivariable framework for operational regime identification, product transition detection, and anomaly detection in industrial pumping systems using SCADA data（三合一框架）
- Anomaly detection method for gas turbines in power plants using conditional variational autoencoder optimized with self-attention
- A novel Order-domain rotating machinery anomaly detection towards non-stationary operating conditions
- A dual-decoupling network for anomaly detection in automotive transmissions under time-varying operating conditions
- Conditional invertible neural network for online-capable monitoring of polymer electrolyte membrane fuel cells
- An Operating Condition-Aware Prototype Signature Memory Method for Anomaly Detection in Energy Storage Systems
- Zero-sample fault early warning of variable-condition diesel engines via masked reconstruction on mechanistic tokens
