# -*- coding: utf-8 -*-
# 第十四批：按指南修正页眉页脚距离、页脚字号和三线表线宽。
import io
import shutil
import sys

TEX = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis-sample.tex"
CLS = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\yanputhesis.cls"
with io.open(CLS, encoding="utf-8") as f:
    s = f.read()
pairs = [
    ("headheight=0.53cm, headsep=0.51cm, footskip=0.79cm", "headheight=1.5cm, headsep=0.51cm, footskip=1.75cm"),
    ("\\fancyfoot[C, C]{\\sWuhao{\\thepage}}", "\\fancyfoot[C, C]{\\sXiaowu{\\thepage}}"),
]
bad = [(i, s.count(o)) for i, (o, n) in enumerate(pairs, 1) if s.count(o) != 1]
if bad:
    print("锚点异常，终止:", bad)
    sys.exit(1)
shutil.copyfile(CLS, CLS + ".bak_format_b14")
for old, new in pairs:
    s = s.replace(old, new)
with io.open(CLS, "w", encoding="utf-8", newline="") as f:
    f.write(s)

with io.open(TEX, encoding="utf-8") as f:
    t = f.read()
old = "\\usepackage{blindtext}"
new = "\\usepackage{blindtext}\n\\setlength{\\lightrulewidth}{1pt} % 三线表第三条线按指南设为1pt"
if t.count(old) != 1:
    print("正文宏包锚点异常，终止:", t.count(old))
    sys.exit(1)
shutil.copyfile(TEX, TEX + ".bak_format_b14")
t = t.replace(old, new)
with io.open(TEX, "w", encoding="utf-8", newline="") as f:
    f.write(t)
print("OK：页眉页脚距离、页脚字号和三线表线宽已按指南调整")
