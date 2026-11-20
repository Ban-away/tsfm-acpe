# -*- coding: utf-8 -*-
# 第十六批：按指南设置各级标题前后空行。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
pairs = [
    ("\\titlespacing{\\chapter}{0pt}{10pt}{0pt}", "\\titlespacing{\\chapter}{0pt}{30pt}{20pt}"),
    ("\\titlespacing{\\section}{0pt}{10pt}{0pt}", "\\titlespacing{\\section}{0pt}{30pt}{20pt}"),
    ("\\titlespacing{\\subsection}{0pt}{10pt}{0pt}", "\\titlespacing{\\subsection}{0pt}{30pt}{20pt}"),
]
bad = [(i, s.count(o)) for i, (o, n) in enumerate(pairs, 1) if s.count(o) != 1]
if bad:
    print("锚点异常，终止:", bad)
    sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_title_blanklines_b16")
for old, new in pairs:
    s = s.replace(old, new)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：各级标题已设置段前30pt、段后20pt（0.5行加前后空行）")
