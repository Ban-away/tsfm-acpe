# -*- coding: utf-8 -*-
# 第二十九批：图表专项审查属实项+可优化项修改，保持现有文风。
import io, shutil, sys
TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
pairs = [
    # 图3-2 截断题注防御性 -> 如实
    (r"纵轴自 0.897 起，位置编码不夸大小幅差异）}",
     r"纵轴自 0.897 起以显示种子间波动，绝对差异见数值标注）}"),
    # 表5-8 restoreIN 判读 -> 不作排序依据
    (r"保留实例归一化（restoreIN） & 0.555 & $+0.073$ & 与 C0 设置相反 \\",
     r"保留实例归一化（restoreIN） & 0.555 & $+0.073$ & 低资源批未收敛，不作排序依据 \\"),
    # 表5-8 解释补匹配预算对照
    (r"组件贡献由 C0 配置下的配对检验与失效对照给出。",
     r"组件贡献由 C0 配置下的配对检验与失效对照给出。restoreIN 在低资源批的反向结果源于训练未收敛；匹配预算的完整框架对照中保留实例归一化使晚段 AUC 由 0.983 降至 0.863（第~3.1.2~节），输入侧改造的必要性由该对照确认。"),
    # 表5-12 题注口径 -> 绝对告警时点
    (r"表列数值为告警时刻至退化标记点的间距，不构成提前量）}",
     r"表列数值为各机组告警时点相对寿命起点的位置（时间步），不表示相对退化起点的提前量）}"),
    # 图2-3 题注补三对名称
    (r"红框标出 $r\geq 0.999$ 的三对共线通道，上三角留空仅为避免重复",
     r"红框标出 $r\geq 0.999$ 的三对共线通道（P15/P21、Ps30/P40、T30/Nc），上三角留空仅为避免重复"),
    # 图5-4 题注去冗余
    (r"（a）晚段 AUC：四种架构接近，next\_ps 略高；（b）正常误报率：next\_ps 显著高于其余三者，约为 self 的 3 倍}",
     r"（a）晚段 AUC；（b）正常误报率；数值与判读见表~\ref{tab:c12-arch} 及正文}"),
    # 表5-10 注补主表交叉引用
    (r"注：Chronos-2 为 5 个种子的均值$\pm$标准差；Moirai 与 MOMENT 沿用其归档得分，工作点与本表一致。",
     r"注：Chronos-2 行与主表表~\ref{tab:method-compare} 同口径（5 种子均值$\pm$标准差）；Moirai 与 MOMENT 沿用其归档得分，工作点与本表一致。"),
    # 0.901 组独立命名
    (r"注：本组训练预算与主配置不同，基准 0.901 与 0.9221 口径不同，数值仅在本组内可比。",
     r"注：本组为轮数扫描组（训练预算与主配置不同），基准 0.901 与主配置 0.9221 口径不同，数值仅在本组内可比。"),
    (r"注：与表~\ref{tab:ep-saturation} 采用相同配置，基准 0.901 仅在本组内可比。",
     r"注：与表~\ref{tab:ep-saturation} 同属轮数/预热扫描组，基准 0.901 仅在本组内可比。"),
]
bad = [(i, s.count(o)) for i, (o, n) in enumerate(pairs, 1) if s.count(o) != 1]
if bad:
    print("锚点异常，终止:", bad); sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_figtable_b29")
for o, n in pairs:
    s = s.replace(o, n)
# 表5-2 删显存行
s = "\n".join(l for l in s.split("\n") if "显存占用" not in l)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：图表审查修改 %d 处 + 删显存行" % len(pairs))
