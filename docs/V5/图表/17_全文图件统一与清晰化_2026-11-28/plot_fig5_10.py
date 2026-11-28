# -*- coding: utf-8 -*-
"""图 5-10：由真实逐通道误差重算，统一字体与有效字号。"""
from pathlib import Path
import matplotlib.pyplot as plt
from thesis_figure_style import use_style, save_figure

OUT = Path(__file__).resolve().parent / "output"

SOURCE = Path(
    r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\04_图表\实验图表\15_早期补充图\绘图_新图.py"
)
text = SOURCE.read_text(encoding="utf-8")
text = text.replace(
    'DATA = os.path.join(ROOT, "实验数据")',
    'DATA = os.path.join(ROOT, "03_实验数据")',
)
ns = {"__name__": "figure_source", "__file__": str(SOURCE)}
exec(compile(text, str(SOURCE), "exec"), ns)


def save_current(fig, _name):
    save_figure(fig, "fig-sensor-onset")


ns["save"] = save_current
ns["style"](9.8)
use_style(9.8)
ns["fig03"]()
print("saved fig-sensor-onset ->", OUT)
