# -*- coding: utf-8 -*-
# 第十七批：修正标题间距。一级标题段前0.5行、段后0行加后空行（单倍行距约14pt）；
# 二、三级标题仅段前0.5行、段后0行，不留空行；取消章顶保留的30pt大间距。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
pairs = [
    ("\\titlespacing{\\chapter}{0pt}{30pt}{20pt}", "\\titlespacing{\\chapter}{0pt}{24pt}{14pt}"),
    ("\\titlespacing{\\section}{0pt}{30pt}{20pt}", "\\titlespacing{\\section}{0pt}{10pt}{0pt}"),
    ("\\titlespacing{\\subsection}{0pt}{30pt}{20pt}", "\\titlespacing{\\subsection}{0pt}{10pt}{0pt}"),
]
bad = [(i, s.count(o)) for i, (o, n) in enumerate(pairs, 1) if s.count(o) != 1]
if bad:
    print("锚点异常，终止:", bad)
    sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_title_fix_b17")
for old, new in pairs:
    s = s.replace(old, new)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：一级标题24pt/14pt（0.5行+小四单倍空行），二三级标题10pt/0pt")
