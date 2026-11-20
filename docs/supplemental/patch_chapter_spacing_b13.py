# -*- coding: utf-8 -*-
# 第十三批：按指南设置一级标题段前段后间距。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
OLD = r"\titlespacing{\chapter}{0pt}{26pt}{16pt}          % 段前0.5行，前后各留一空行"
NEW = r"\titlespacing{\chapter}{0pt}{10pt}{0pt}           % 按指南：段前0.5行，段后0行"
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
if s.count(OLD) != 1:
    print("锚点异常，终止:", s.count(OLD))
    sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_chapter_spacing_b13")
s = s.replace(OLD, NEW)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：一级标题段前段后间距已按指南设置")
