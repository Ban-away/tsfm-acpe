# -*- coding: utf-8 -*-
# 第十九批：GT-SysID 增益按两种口径精确表述，并修正符号描述。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
OLD = "GT-SysID 用于检验工况历史输入是否改善动态辨识。在三条长轨迹、四种历史长度（15/30/60/120）的正式对照中，动态历史相对无驱动的平均增益接近零（约 0.1\\%），符号随目标与历史长度变化：Fnet 与 T45 多为正，N2 在各历史长度下均为负。扩展到其余 30 条轨迹后，相对无驱动的平均增益为 30.3\\%，相对 shuffle 为 29.8\\%；按目标平均增益分别为 Fnet 0.311、N1 0.308、N2 0.344、T45 0.329、Wf 0.223。增益并非普遍成立：FC\\_8 与 FC\\_9 为负，FC\\_lin\\_1 相对无驱动接近零、相对 shuffle 为负，按目标和轨迹分解后才能看到差异。由此，动态历史输入应作为待验证的条件变量，而不能先验地认定为有效。"
NEW = "GT-SysID 用于检验工况历史输入是否改善动态辨识。在三条长轨迹、四种历史长度（15/30/60/120）的正式对照中，动态历史相对无驱动的总体平均增益接近零（约 0.1\\%），符号随目标与历史长度变化：Fnet 与 T45 在各历史长度下均为正，N2 在各历史长度下均为负，N1 与 Wf 随历史长度改变符号。扩展到其余 30 条轨迹后，按逐轨迹平均的增益为 30.3\\%（相对 shuffle 为 29.8\\%），按合并 NRMSE 计算为 36.1\\%（相对 shuffle 为 35.9\\%）；分目标的逐轨迹平均增益分别为 Fnet 0.311、N1 0.308、N2 0.344、T45 0.329、Wf 0.223。增益并非普遍成立：FC\\_8 与 FC\\_9 为负，FC\\_lin\\_1 相对无驱动接近零、相对 shuffle 为负，按目标和轨迹分解后才能看到差异。由此，动态历史输入应作为待验证的条件变量，而不能先验地认定为有效。"

with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
if s.count(OLD) != 1:
    print("锚点异常，终止:", s.count(OLD))
    sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_gt_precision_b19")
s = s.replace(OLD, NEW)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：GT-SysID 增益已按两种口径精确表述")