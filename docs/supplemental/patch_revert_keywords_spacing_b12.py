# -*- coding: utf-8 -*-
# 第十二批：恢复模板规定的关键词间距，不再人为压缩。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
pairs = [
    ("""\\renewenvironment{keywords}{%
    \\vspace{-8pt}\\par""", """\\renewenvironment{keywords}{%
    \\vspace{1\\baselineskip}\\par"""),
    ("""\\renewenvironment{engkeywords}{%
    \\vspace{-8pt}\\par""", """\\renewenvironment{engkeywords}{%
    \\vspace{1\\baselineskip}\\par"""),
]
bad = [(i, s.count(o)) for i, (o, n) in enumerate(pairs, 1) if s.count(o) != 1]
if bad:
    print("锚点异常，终止:", bad)
    sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_revert_keywords_spacing_b12")
for old, new in pairs:
    s = s.replace(old, new)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：已恢复模板规定的关键词间距")
