# -*- coding: utf-8 -*-
# 第十五批：按示例风格精简各章小结，不改变标题格式。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
shutil.copyfile(TEX, TEX + ".bak_summary_b15")


def replace_between(text, start, end, replacement, label):
    if text.count(start) != 1 or text.count(end) != 1:
        print("锚点异常", label, text.count(start), text.count(end))
        sys.exit(1)
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + replacement + text[j:]


s = replace_between(
    s,
    "本章围绕燃机运行异常状态检测这一问题，完成了背景梳理、现状评述与研究定位三项工作。",
    "\\chapter{时序大模型检测理论基础与燃机运行数据特性}",
    """本章梳理燃机退化检测的研究背景与现有方法局限，明确渐变退化以水平漂移为主要表现，固定阈值难以兼顾早期漏报与工况误报。由此确定以预训练时序大模型为骨干，通过输入表示改造恢复水平信息，并以极小参数的条件化调制重建多工况重构基准。全文遵循阈值无关指标为主、验证集定阈值和机组级划分三项评测约定，保证结果可复现、可复算。
\\chapter{时序大模型检测理论基础与燃机运行数据特性}""",
    "第一章小结",
)

s = replace_between(
    s,
    "本章建立了全文方法设计的两条主线：任务定义与数据基础，理论依据与组件选择。",
    "\\chapter{基于时序大模型的燃机异常检测框架研究}",
    """本章确定任务定义、数据基础与组件选择。燃机数据具有非平稳、多工况和异常样本稀缺等特性，退化主要表现为水平漂移，因此健康基准必须随工况变化，输入侧必须保留水平信息。本文以 N-CMAPSS 为主数据集、C-MAPSS 为迁移对照，采用按机组划分和训练验证测试严格分离的协议，并以预训练时序表征、变分重构与条件化调制作为方法基础。
\\chapter{基于时序大模型的燃机异常检测框架研究}""",
    "第二章小结",
)

s = replace_between(
    s,
    "本章围绕燃机渐变退化检测需求，给出 Chronos-FRD 的完整设计。",
    "\\chapter{多工况条件下的重构基准建模方法研究}",
    """本章给出 Chronos-FRD 的输入侧与重构侧设计：以全局统计和恒等映射保留退化水平信息，以变分隐空间和弱 KL 正则构造重构判据，再以高百分位阈值与连续越线机制转化为检测结果。预训练编码器负责提供时序表征，重构头负责形成正常基准，异常分数由重构误差聚合得到。该结构直接对应预训练先验失效、水平信息丢失和确定性重构过拟合三类问题。
\\chapter{多工况条件下的重构基准建模方法研究}""",
    "第三章小结",
)

s = replace_between(
    s,
    "本章处理多工况条件下重构基准的漂移问题。",
    "\\chapter{燃机运行异常检测方法的实验验证与分析}",
    """本章针对多工况下重构基准漂移，采用四维工况向量嵌入与隐空间特征线性调制，使重构基准随工况连续变化。调制网络与主模型联合优化，零初始化和工况窗口配对保证训练初期为恒等变换。该设计从基准层面处理工况差异，而不是仅依赖判据层阈值调整。
\\chapter{燃机运行异常检测方法的实验验证与分析}""",
    "第四章小结",
)

s = replace_between(
    s,
    "本章在统一评测协议下对 Chronos-FRD 框架做了系统验证：",
    "\\chapter{总结与展望}",
    """本章完成方法对比、组件消融、预训练价值、跨数据集泛化与检测时效验证。框架综合得分 0.9221，优于同协议 CNN-AE（0.8420）和 LOF（0.7809）；工况条件化提升 0.0445 且显著，输入侧改造失效时检测接近随机。N-CMAPSS 子集间迁移无失效子集，跨机组共用阈值使健康段误报率达到 9\\%--28\\%，自标定后一台机组提前约 20 小时告警。补充实验进一步表明，ARX 在 UCI-MGT 上优于 NARX 与简化状态空间模型，Independent 的功率与温度响应可支持受控异常识别，配对残差提供故障可检性的参考上界。
\\chapter{总结与展望}""",
    "第五章小结",
)

with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：各章小结已按示例风格精简")
