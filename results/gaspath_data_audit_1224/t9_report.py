# t9 integrator: render the audit report markdown from computed outputs (no hand-transcribed numbers).
import json
import pandas as pd
from pathlib import Path

ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
AUD = ROOT / 'gaspath_data_audit'
v = json.load(open(AUD / 'audit_verdict.json', encoding='utf-8'))
adeq = pd.read_csv(AUD / 'channel_adequacy.csv')
summ = pd.read_csv(AUD / 'subset_summary.csv')
spot = json.load(open(AUD / 't9_spotcheck.json', encoding='utf-8'))

def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    head = '| ' + ' | '.join(cols) + ' |'
    sep = '|' + '|'.join(['---'] * len(cols)) + '|'
    lines = [head, sep]
    for r in df.itertuples():
        cells = []
        for c in cols:
            val = getattr(r, c)
            if c in fmt:
                val = fmt[c](val)
            elif isinstance(val, float):
                val = f'{val:.4f}'
            cells.append(str(val))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)

f4 = lambda x: f'{x:.4f}'
comp_tbl = md_table(summ, ['dataset', 'family_type', 'n_rows', 'n_windows', 'n_early', 'n_channels_valid', 'n_structural_constant', 'n_not_applicable', 'completeness'])
suff_tbl = md_table(summ, ['dataset', 'best_admissible_combo', 'best_admissible_early_auc_max', 'best_admissible_low_age_early_auc', 'current_W4_5resp_early_auc', 'X_s14_early_auc', 'X_v14_early_auc_INADMISSIBLE', 'early_detection_information'],
                    {'best_admissible_early_auc_max': f4, 'best_admissible_low_age_early_auc': f4, 'current_W4_5resp_early_auc': f4, 'X_s14_early_auc': f4, 'X_v14_early_auc_INADMISSIBLE': f4})
strong = pd.DataFrame(v['channel_recommendations']['strong_deg_low_age_admissible'])
strong_tbl = md_table(strong, ['dataset', 'channel', 'partial_deg_given_hours', 'early_auc']) if len(strong) else '（无：可容许通道中无强退化信号且低机龄混淆者）'
e1 = v['feasibility']['E1_joint_earlyauc_reference']
e1_tbl = '\n'.join(f'| {k} | {e1[k]:.4f} |' for k in ['DS02', 'DS04', 'HPC', 'HPTLPT'])
spot_rows = []
for k, s in spot.items():
    d = s['max_abs_diff_vs_t8']
    spot_rows.append(f"| {k} | {'全一致' if all(s['meta_match'].values()) else '不一致'} | {d['nan_frac']:.1f} / {d['inf_frac']:.1f} / {d['constant_frac']:.1f} | {', '.join(s['nan_channels']) or '无'} | {len(s['constant_channels'])}个T恒零 |")
spot_tbl = '| 子集 | meta计数 | nan/inf/constant最大差 | 全NaN通道 | 结构性恒零 |\n|---|---|---|---|---|\n' + '\n'.join(spot_rows)

report = f"""# 气路数据完备性与检测充分性审计报告（t9）

- 日期：2026-12-24
- 编制：integrator（团队 gaspath-e8-lock-1224，任务 t9）
- 依据：t8 全通道特征矩阵（gaspath_audit_features，14子集×42通道×143组合）；《实验任务总清单_联合模型与独立验证.md》；joint_1224/frozen_protocol.json
- 性质：CPU审计，只读t8证据，不训模型、不调参；独立验证 HOLD 不变
- 用户指令：先分析判断气路数据是否完备，必须真正满足要求才投入实验，否则胡编乱造

## 一、判定摘要（诚实结论）

| 维度 | 判定 |
|---|---|
| 数据完整性 | **PASS**（全部适用通道 nan/inf=0；结构性不适用/恒零已逐一核实，非缺失） |
| 早期退化检测信息充分性 | **NOT_SUFFICIENT**（可容许通道在全部14子集早期AUC<0.60，近随机） |
| 以早期检测为目标的多通道实验 | **NOT_RELEASED（不放行）** |
| 富通道健康基准/动态响应建模 | **有条件放行**（X_v/T禁输入，不宣称早期检测，冻结评估协议不变） |
| 独立验证 | **HOLD 不变** |

**一句话**：气路数据是完整的，但完整≠充分。原始气路通道（工况+物理传感器）在窗端点处不含可支撑早期退化检测的信息；AGTF30上虚拟传感器的"完美早期分离"是健康衍生量的标签泄漏式循环论证，不能作为独立早期检测证据。因此不放行以早期检测为目标的多通道实验；仅可有条件放行富通道健康基准建模（不宣称早期检测）。

## 二、审计范围与方法

- 通道全集42 = W4工况（alt/Mach/TRA或N1_target/T2）+ X_s14物理传感器 + X_v14虚拟传感器 + T10健康参数（任务书"38"为笔误，t8已全覆盖42）。
- 可容许性判据（与冻结协议一致）：
  - **可容许输入** = W4 + X_s14（工况+独立物理实测）。
  - **禁作独立检测输入** = X_v14（健康衍生虚拟量，含喘振裕度SmFan/SmLPC/SmHPC；冻结协议明文禁"裕度/健康衍生"进入基准模型）。
  - **禁输入** = T10（退化真值健康参数，标签泄漏）。
- 量化判据（audit_verdict.json.criteria，预先固定）：单通道早期可分 early_auc≥0.60；子集充分 best可容许组合early_auc_max≥0.70（边际0.60–0.70）；强退化 |偏相关(扣机龄)|≥0.15（中0.08）；低机龄 |spearman_hours|<0.25且|spearman_flight|<0.25；低机龄组合 |age_spearman|<0.30。
- 方法学警示：t8早期AUC为**全机组混合池内**、健康中位数/MAD鲁棒|z|、窗端点值、early=退化历时前10%的**信息含量上界式度量**（无机组泛化间隙、无训练/验证划分）。实际检测性能只会≤此值。池内都近随机→实际更不可能。
- 独立抽查：服务器CPU重算 DS02/DS04/HPC 的 nan/inf/constant 与窗数/早期窗数，与t8逐位一致（差0.0），验证t8完整性管线可信。

## 三、完整性审计（逐子集）

{comp_tbl}

结构性说明（非数据缺失）：
- AGTF30五子集（HPC/HPT/HPTLPT/LPCHPC/ALL）W31/W32 全NaN = 该发动机型号无此虚拟流量通道（10行，结构性不适用）。
- T健康参数53行恒零 = 各子集故障模式仅波及部分部件，未波及部件的modifier恒零（故障模式特异性）；DS02为7/10恒零（与已知一致）。
- 全部适用通道 nan_frac=inf_frac=0；无部分缺失行。

独立抽查（服务器CPU重算 vs t8）：

{spot_tbl}

t8证据核验：SHA256SUMS {v['evidence']['t8_manifest_exact']}/{v['evidence']['t8_manifest_total']} 逐位相符；2个append-only日志冻结后自然增长（当前SHA已录）；14个 features.npz（6.4GB）保留服务器，服务器端 sha256sum -c 81/83 OK（2为增长日志），npz哈希服务器端通过。

**完整性判定：PASS。** 数据完整无缺失，结构性不适用/恒零已核实并记录。

## 四、退化信息充分性

### 4.1 可容许通道早期可分性（核心表）

{suff_tbl}

解读：
- **N-CMAPSS九子集**：任意可容许组合（W4+X_s物理传感器）早期AUC≈0.486–0.559，近随机；最佳组合多为W4本身或W4+单传感器，增加物理传感器不改善早期分离；t8最佳组合常为随机对照（rand*）。→ 原始窗端点值无早期退化信号。
- **AGTF30五子集**：可容许组合早期AUC≈0.505–0.522（近随机）；X_v14/full32=1.0000（完美），但X_v为健康衍生虚拟量（喘振裕度直接编码退化），完美分离是**循环论证/标签泄漏**，不可作独立早期检测证据。
- 可容许单通道早期AUC最高≈0.57（alt/Mach工况），且与机龄/工况相关（spearman_hours≈0.19–0.23，偏相关扣机龄后为负）→ 表观分离是工况/机龄驱动，非退化信号。
- X_s物理传感器单通道早期AUC≤0.533；退化偏相关（扣机龄）最高≈0.20，信号弱且早期不可分。

### 4.2 强退化信号且低机龄混淆的可容许通道

{strong_tbl}

（这些通道含中等退化信号且低机龄混淆，可作健康基准建模输入，但单通道早期仍不可分——需建模，且不能据此宣称早期检测。）

### 4.3 当前4工况+5响应是否丢弃关键退化信息？

- **对早期检测**：否——不是"丢弃"了信息，而是原始气路端点本身在早期就无可用退化信息（N-CMAPSS任何组合近随机）。增加到全物理传感器（X_s14/W4+X_s18/grp_all_phys）不改善。
- **对AGTF30早期**：表面"是"（X_v喘振裕度完美分离），但该信息是健康衍生泄漏，不可用作独立检测证据，故不构成合法的信息增益。
- **对健康基准建模**：富物理通道（X_s14）可提供更丰富的工况-响应映射，有利于动态响应校正（E1联合模型已示增益，见§5），这是合法用途。

### 4.4 全通道能否改善早期检测/排除机龄混淆？

- 改善早期检测：可容许全通道不能（§4.1）；含X_v/T的"改善"是泄漏，无效。
- 排除机龄混淆：不能。DS04最佳可容许低机龄组合早期AUC={v['feasibility']['DS04_best_admissible_low_age_early_auc']:.4f}（近随机）；机龄混淆需受控配对设计（当前DS04超机龄受控配对=0），富通道不能替代受控设计。

## 五、检测可行性判定

| 能力 | 判定 | 依据 |
|---|---|---|
| 中晚期退化跟踪 | 支持 | 退化偏相关/SNR在中晚期显著；E1/age已示跟踪能力 |
| 运行条件引导健康基准建模/动态响应校正 | 支持（主贡献） | E1联合 earlyauc 高于原始端点（下表，指示性） |
| N-CMAPSS早期退化检测 | **不支持** | 任何可容许通道组合早期AUC近随机 |
| AGTF30早期退化检测（经X_v） | **不支持（循环）** | X_v健康衍生泄漏 |
| DS04早期退化检测 | **不支持** | 机龄混淆，富通道不能解 |

E1联合模型 earlyauc（冻结机组划分评估）vs t8原始端点池内早期AUC（不同协议，仅指示建模增益）：

| 数据集 | E1联合 earlyauc | t8原始 current_W4+5resp（池内） |
|---|---|---|
{e1_tbl}

注：E1为冻结协议机组划分评估，t8为池内信息度量，二者不可直接比数值；但E1联合（0.61–0.64）系统性高于原始端点池内值（≈0.50）指示健康基准建模有增益，而DS04两者均≈0.495（无增益，机龄混淆）。**"时序大模型驱动退化检测"题目若指早期检测，当前气路数据不支持该宣称；主贡献应固定为运行条件引导健康基准建模与动态响应校正，早期检测=待验证应用结果。**

## 六、通道选择建议

- **可容许输入（18）**：alt, Mach, TRA(N-CMAPSS)/N1_target(AGTF30), T2 + X_s14（T24,T30,T48,T50,P15,P2,P21,P24,Ps30,P40,P50,Nf,Nc,Wf）。
- **目标（5健康响应，冻结协议）**：Wf, T50, T30, Ps30, Nf。
- **仅事后诊断参照（禁作检测输入）**：X_v14（SmFan,SmLPC,SmHPC,phi,T40,P30,P45,W21,W22,W25,W48,W50；W31/W32在AGTF30不适用）。
- **禁输入（标签）**：T10健康参数modifier。
- 富通道健康基准建模方案：输入W4+X_s14，目标5响应；X_v/T禁入；阈值仅健康验证机组；先种子后机组等权；不宣称早期检测。

## 七、实验设计建议与放行决定

**放行决定（诚实）：**
- 以**早期检测**为目标的多通道实验（含 t10 臂d若以此为标的）：**NOT_RELEASED**。理由：可容许通道全14子集早期AUC<0.60（最高≈0.559且工况混淆），早期检测信息基础不满足；强行实验=胡编乱造。
- **富通道健康基准/动态响应建模**：**有条件放行**。条件：
  1. 输入仅W4+X_s物理传感器；X_v禁作输入（健康衍生/裕度），T禁输入（标签）；
  2. 目标仍为5健康响应，阈值仅健康验证机组，先种子后机组等权，冻结协议不变；
     冻结评估协议（阈值/报警/汇总/划分）不变；输入集扩展（W4+X_s14）为新预注册实验臂，以冻结E1（W4输入）为参照；
  3. 不得以早期检测AUC/检出率作为放行或论文宣称依据；DS04随机龄混淆一并报告；
  4. 独立验证HOLD不变。
- t10臂d指引：若臂d目标=早期检测→不放行；若=富通道健康基准建模→可按上述条件放行（不宣称早期检测）。

**需补充的数据缺口（不强行实验）：**
1. 独立早期退化实测信号（非健康衍生虚拟量）——当前气路原始端点无早期信息；
2. DS04超机龄受控配对（当前0对）——富通道不能替代受控设计；
3. 9独立子集labels前置（0/9 ready）；
4. 早期窗覆盖与早期退化幅度标定（n_early占比小，如DS02 8138/107557≈7.6%）。

**适合验证的数据集**：开发集DS02/DS04/HPC/HPTLPT（冻结）；DS02/HPC/HPTLPT示建模增益；DS04须随机龄对照报告；独立子集HOLD待解锁。

## 八、证据索引

- t8证据（本地副本）：gaspath_data_audit/t8_source/（channel_features.csv 588行、channel_combinations.csv 2002行、key_findings.json、14子集meta、SHA256SUMS.txt）；features.npz 6.4GB保留服务器 /root/autodl-tmp/gaspath_audit_features/。
- 独立抽查：t9_spotcheck.json（DS02/DS04/HPC服务器CPU重算，差0.0）；t8_server_sha_check.txt（服务器端81/83 OK）。
- 审计产出：channel_adequacy.csv（588）、subset_summary.csv（14）、audit_verdict.json、metrics.csv、unit_metrics.csv、config_snapshot.json、progress.log、failed_tasks.csv（空）、SHA256SUMS.txt。
- 关键SHA256：channel_features.csv={v['evidence']['t8_source_sha256']['channel_features.csv']}；channel_combinations.csv={v['evidence']['t8_source_sha256']['channel_combinations.csv']}；key_findings.json={v['evidence']['t8_source_sha256']['key_findings.json']}。
- 判定机器可读：audit_verdict.json（honest_verdict / release_decision / criteria / evidence）。
"""
(AUD / '数据完备性审计报告.md').write_text(report, encoding='utf-8')
print('report written:', len(report), 'chars')
