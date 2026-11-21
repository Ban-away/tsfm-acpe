# -*- coding: utf-8 -*-
# 第二十三批：修正公式上间距(amsmath重置)与图表浮动间距叠加。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
ANCHOR = "\\renewcommand{\\tabularxcolumn}[1]{m{#1}}             % 表格X列竖向居中（指南3.5.3单元格居中）"
INSERT = ANCHOR + "\n" + r"""% 公式间距：指南3.5.3未规定公式行距(20pt固定行距仅针对3.5.2内文)。
% 正文\baselineskip=20pt被公式继承导致上隙偏大，上间距-10pt补偿继承行距、下间距8pt，使各式上下均有适度边距(最小上隙约13pt,无重叠)。
\renewcommand{\sDefault}{\fontsize{12pt}{20pt}\selectfont
  \global\setlength{\abovedisplayskip}{-10pt}%
  \global\setlength{\belowdisplayskip}{8pt}%
  \global\setlength{\abovedisplayshortskip}{-10pt}%
  \global\setlength{\belowdisplayshortskip}{8pt}}
% 图表与正文间距：按指南3.5.3“段前0.5行”取10pt，避免默认intextsep/textfloatsep与题注skip叠加。
\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}
\setlength{\floatsep}{10pt plus 2pt minus 2pt}
\setlength{\intextsep}{10pt plus 2pt minus 2pt}
\captionsetup[table]{aboveskip=0pt, belowskip=0pt}
"""
with io.open(TEX, encoding="utf-8") as f:
    s = f.read()
if s.count(ANCHOR) != 1:
    print("锚点异常:", s.count(ANCHOR)); sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_eqfloat_b23")
s = s.replace(ANCHOR, INSERT)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("OK：公式与图表间距修正已插入")