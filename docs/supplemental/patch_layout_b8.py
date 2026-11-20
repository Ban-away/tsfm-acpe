# -*- coding: utf-8 -*-
# 第八批：压缩摘要与小结、合并表2-5/2-6相邻段落、AI说明并入研究局限。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
shutil.copyfile(TEX, TEX + ".bak_layout_b8")


def replace_between(text, start, end, replacement, label):
    if text.count(start) != 1 or text.count(end) != 1:
        print("锚点异常", label, text.count(start), text.count(end))
        sys.exit(1)
    i = text.index(start)
    j = text.index(end, i)
    if replacement.rstrip().endswith(end):
        return text[:i] + replacement + text[j + len(end):]
    return text[:i] + replacement + text[j:]


s = replace_between(
    s,
    "    燃气轮机在高温、高压、高转速条件下长期运行，关键部件性能随运行时间累积而缓慢劣化",
    "\\end{abstract}",
    """    燃气轮机关键部件随运行时间累积而缓慢退化，早期漂移微弱且正常基准随工况变化。本文以预训练时序大模型为基础提出 Chronos-FRD 检测框架，研究预训练先验如何转化为检测能力以及重构基准如何随工况调整。

    针对实例归一化抹除水平漂移的问题，本文以训练集全局标准化和恒等映射保留退化信息，采用变分隐空间重构与通道最大聚合构造异常分数，并用连续多窗越线抑制偶发误报。工况向量经 FiLM 生成缩放和平移参数，调制隐空间，使各工况共享编码器而形成各自的重构基准，新增调制参数约 640 个。

    N-CMAPSS 主实验中，框架综合得分 0.9221，5 个随机种子的标准差为 0.0083，晚段 AUC 为 0.983、PR-AUC 为 0.941，优于 12 种基线中最强的 CNN-AE（0.8420）。工况条件化提升 0.0445，经 Holm 校正后 $p=0.003$；保留逐窗实例归一化时检测能力接近随机。迁移实验 24 次运行均值为 0.872，未出现失效子集。跨机组共用阈值使健康段误报率升至 9\\%--28\\%，机组内自标定后，一台机组在退化起点前约 20 小时告警，其余确认时点落在起点前后十小时量级。

    补充实验覆盖控制响应与配对一致性：UCI-MGT 上 ARX 的受控关系异常中位 AUC 为 0.878，Independent 真实正常数据上的功率与温度合成异常 AUC 为 0.854--0.963，FDI DS04 的 obs--truth 配对 AUC 为 0.876，AeroEngine 原 E3 在 Noise0 上的 Window AUC 为 0.958。上述结果分别属于无标签动态响应、特权参考上界和仿真故障验证，不等同于真实故障检出率。方法适用于健康样本充足、工况覆盖实际运行区间且退化信号高于域偏移与噪声的场景，尚未验证完整启停过程和同步前后机匣振动。
    \\end{abstract}""",
    "摘要",
)

s = replace_between(
    s,
    "    \\noindent Gas turbines run for long periods under high temperature, high pressure and high speed, and the performance of key components degrades slowly as operating time accumulates.",
    "\\end{engabstract}",
    """    \\noindent Gas turbine components degrade gradually as operating time accumulates. Early drift is weak, while the healthy baseline varies with operating conditions. This thesis proposes the Chronos-FRD framework to examine how a pretrained prior can support detection and how the reconstruction baseline can follow those conditions.

    Per-window instance normalization removes level drift before encoding. The input is therefore rebuilt with global standardization and an identity mapping, while a variational latent-space reconstruction with channel-wise max pooling supplies anomaly scores. Consecutive-window confirmation suppresses sporadic alarms. A FiLM branch maps operating conditions to scaling and shifting parameters and modulates the latent space, so that each condition retains its own baseline with only about 640 additional parameters.

    On N-CMAPSS, the framework reaches a composite score of 0.9221 with a standard deviation of 0.0083 over five seeds, a late-stage AUC of 0.983 and a PR-AUC of 0.941, exceeding the strongest CNN-AE baseline at 0.8420. Condition modulation improves the score by 0.0445 ($p=0.003$ after Holm correction), while retaining per-window normalization leaves detection close to chance. The 24 migration runs average 0.872 without a failing subset. A shared cross-unit threshold raises the healthy-segment crossing rate to 9--28\\%; after per-unit self-calibration, one unit alarms about 20 hours before the labelled onset, while the remaining confirmations occur within roughly ten hours of it.

    Additional experiments cover control response and paired consistency: ARX reaches 0.878 on UCI-MGT, synthetic power and temperature anomalies on Independent reach 0.854--0.963, FDI DS04 reaches 0.876 with obs--truth pairing, and the original AeroEngine E3 reaches 0.958 under Noise0. These results concern unlabeled dynamic response, a privileged reference upper bound and simulated faults respectively, rather than real-fault detection rates. The method requires sufficient healthy samples, operating-condition coverage and degradation exceeding domain shift plus noise. Full start-stop cycles and synchronized casing vibration remain unverified.
    \\end{engabstract}""",
    "英文摘要",
)

# 将表2-5前的两句移到表格之前，避免表2-5与表2-6之间夹入正文。
s = replace_between(
    s,
    "第~5.5.2~节另设留出机组 u20，“配置选择”与“最终评估”由此进一步分开。",
    "两类数据的用途汇总于表~\\ref{tab:datasets}。",
    "第~5.5.2~节另设留出机组 u20，用于进一步区分配置选择与最终评估。N-CMAPSS 与 C-MAPSS 两类数据的用途见表~\\ref{tab:datasets}。",
    "表格位置",
)

s = replace_between(
    s,
    "本章围绕燃机运行异常状态检测这一问题，完成了背景梳理、现状评述与研究定位三项工作。",
    "\\chapter{时序大模型检测理论基础与燃机运行数据特性}",
    """本章围绕燃机运行异常检测，完成背景、现状与研究定位。燃机退化以同一工况下的水平漂移为主，固定阈值难以同时控制早期漏报与工况误报；时序基础模型虽能提供通用表征，但逐窗归一化会删除检测所需的水平信息，健康基准也必须随工况调整。由此，本文确定以预训练时序大模型为骨干、以输入表示改造恢复水平信息、以极小参数的条件化调制重建多工况重构基准的技术路线。

全文遵循三项评测约定：以阈值无关指标为主、阈值相关指标为辅，阈值仅从验证集健康段确定，训练、验证与测试按机组严格分离。它们分别约束分数解释、工作点选择和评估独立性，保证结果可复现、可复算。

后续章节依次处理输入侧水平盲区、多工况重构基准、系统评测与适用边界，避免把方法容量误当作跨工况泛化能力。
\\cleardoublepage""",
    "第一章小结",
)

s = replace_between(
    s,
    "本章处理多工况条件下重构基准的漂移问题。",
    "\\chapter{燃机运行异常检测方法的实验验证与分析}",
    """本章处理多工况下重构基准漂移的问题。工况变化造成的偏移远超早期退化信号，统一重构基准因此在误报与漏报两个方向失效。本文以四维工况向量嵌入为条件表示，在变分隐空间上进行特征线性调制，并与主模型联合优化，使重构基准随工况连续变化。调制网络零初始化与工况窗口配对保证训练初期退化为恒等变换，组件有效性由第~4.5~节验证。
\\chapter{燃机运行异常检测方法的实验验证与分析}""",
    "第四章小结",
)

s = replace_between(
    s,
    "本章在统一评测协议下对 Chronos-FRD 框架做了系统验证：",
    "\\chapter{总结与展望}",
    """本章在统一评测协议下完成方法对比、组件消融、预训练价值、跨数据集泛化与检测时效验证。框架综合得分 0.9221，优于同协议 CNN-AE（0.8420）和 LOF（0.7809）；工况条件化提升 0.0445，且经 Holm 校正后显著。输入侧改造的必要性由失效路径给出，变分正则与重构目标主要影响性能上限。N-CMAPSS 子集间迁移无失效子集，跨机组共用阈值使健康段误报率达到 9\\%--28\\%，自标定后一台机组提前约 20 小时告警，其余在退化起点前后十小时量级确认。

补充结果限定了这些结论的适用范围：ARX 在 UCI-MGT 上优于 NARX 与简化状态空间模型，Independent 的功率与温度响应可支持受控异常识别，FDI 与 Aero 的配对残差提供故障可检性的参考上界，GT-SysID 的动态增益随轨迹和目标变化。部署仍需满足健康样本充足、工况覆盖实际区间、退化信号高于域偏移与噪声之和，长期重标定节奏和告警抑制效果需另行验证。
\\chapter{总结与展望}""",
    "第五章小结",
)

s = replace_between(
    s,
    "\\section{人工智能生成合成内容说明}",
    "\\bibliographystyle{nputhesis}",
    """此外，本文研究过程中使用人工智能工具辅助完成部分实验脚本编写、图表生成和文字修订。实验数据均来自公开数据集或明确标注的受控合成异常，结果由可复现脚本计算生成。人工智能未替代研究者的实验设计、数据核验与结论判断，作者对最终内容负责。

\\bibliographystyle{nputhesis}""",
    "AI说明位置",
)

with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：摘要、表格位置、三处小结与AI说明位置已调整")
