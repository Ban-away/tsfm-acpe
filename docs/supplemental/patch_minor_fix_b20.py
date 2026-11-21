# -*- coding: utf-8 -*-
# 第二十批：按归档修正4处次要表述（确定性重构数值与配置、立刻、落地×2、FiLM命名）。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()

pairs = [
    # 1. 确定性重构：数值0.86->0.84，配置描述与归档I_chronos_deterministic(remove_in=True,no FiLM,no VAE)一致
    (
        "在未做输入侧改造与工况条件化的直接使用配置下，以确定性自编码器重构输入窗口，AUC(late) 停留在约 0.86。",
        "在仅完成输入侧改造、未引入工况条件化与变分正则的配置下，以确定性自编码器重构输入窗口，AUC(late) 均值约 0.84。",
    ),
    # 2. 立刻 -> 完整框架与充分训练
    (
        "把该层换成恒等归一化（IdentityNorm）之后，检测性能立刻回到可用水平。",
        "把该层换成恒等归一化（IdentityNorm），并配合完整框架与充分训练后，检测性能回到可用水平。",
    ),
    # 3. 落地 x2
    (
        "其灵敏度与稳健性在很大程度上决定整套 PHM 体系能否在工程上落地。",
        "其灵敏度与稳健性在很大程度上决定整套 PHM 体系能否工程化应用。",
    ),
    (
        "指出统计特征与工况信息的结合是工程落地的关键",
        "指出统计特征与工况信息的结合是工程应用的关键",
    ),
    # 4. FiLM 命名澄清
    (
        "为进一步核验 Chronos-FiLM 是否优于无调制的同类结构，在 RTX 3090 上补充了同协议 GPU 对照。",
        "为进一步核验条件调制在动态响应任务中的作用，在 RTX 3090 上补充了同协议 GPU 对照。该对照以一步动态响应预测头替代主框架的重构判据，含 FiLM 调制与无调制两个变体；下文以 Chronos-FiLM 指代含调制变体，以区别于重构主框架 Chronos-FRD。",
    ),
]
bad = [(i, s.count(o)) for i, (o, n) in enumerate(pairs, 1) if s.count(o) != 1]
if bad:
    print("锚点异常，终止:", bad)
    sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_minor_fix_b20")
for old, new in pairs:
    s = s.replace(old, new)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：4处次要表述已按归档修正")