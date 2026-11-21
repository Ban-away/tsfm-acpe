# -*- coding: utf-8 -*-
# 第二十三批：修正公式上间距(amsmath重置)与图表浮动间距叠加。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
ANCHOR = "\\renewcommand{\\tabularxcolumn}[1]{m{#1}}             % 表格X列竖向居中（指南3.5.3单元格居中）"
INSERT = ANCHOR + "\n" + r"""% 公式上下间距：模板\AtBeginDocument设0pt会被amsmath在\selectfont时重置，
% 故在正文字号命令\sDefault选字号后全局重设，保持模板0pt意图(单行公式上隙为20pt固定行距固有表现,非叠加)。
\renewcommand{\sDefault}{\fontsize{12pt}{20pt}\selectfont
  \global\setlength{\abovedisplayskip}{0pt}%
  \global\setlength{\belowdisplayskip}{0pt}%
  \global\setlength{\abovedisplayshortskip}{0pt}%
  \global\setlength{\belowdisplayshortskip}{0pt}}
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