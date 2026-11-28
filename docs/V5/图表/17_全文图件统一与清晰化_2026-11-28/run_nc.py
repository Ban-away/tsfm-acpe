# -*- coding: utf-8 -*-
"""生成论文使用的四张 N-CMAPSS 图，并按既定规则直接裁切矢量 PDF。"""
from pathlib import Path
import pymupdf
import matplotlib.pyplot as plt
from PIL import Image
import source_nc_plots as nc

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

nc.style()
for func in (nc.fig_nc05, nc.fig_nc03, nc.fig_nc01, nc.fig_nc02):
    with plt.rc_context({"font.size": 10.4}):
        func()


def bands(flags):
    out, start, cur = [], 0, flags[0]
    for i in range(1, len(flags)):
        if flags[i] != cur:
            out.append((start, i - 1, cur))
            start, cur = i, flags[i]
    out.append((start, len(flags) - 1, cur))
    return out


def crop_nc(source_stem, target_stem):
    im = Image.open(OUT / f"{source_stem}.png").convert("RGB")
    w, h = im.size
    gray = im.convert("L")
    px = gray.load()
    rowflags = [any(px[x, y] < 240 for x in range(0, w, 2)) for y in range(h)]
    rb = bands(rowflags)
    top, bottom = rb[2][1] + 1, rb[-2][0]
    colflags = [any(px[x, y] < 240 for y in range(top, bottom, 2)) for x in range(w)]
    keep = [b for b in bands(colflags) if b[2]]
    pad = 18
    left = max(0, keep[0][0] - pad)
    right = min(w, keep[-1][1] + 1 + pad)

    doc = pymupdf.open(OUT / f"{source_stem}.pdf")
    page = doc[0]
    r = page.rect
    page.set_cropbox(pymupdf.Rect(
        r.x0 + r.width * left / w, r.y0 + r.height * top / h,
        r.x0 + r.width * right / w, r.y0 + r.height * bottom / h,
    ))
    doc.save(OUT / f"{target_stem}.pdf", garbage=4, deflate=True)
    doc.close()
    im.crop((left, top, right, bottom)).save(OUT / f"{target_stem}.png", optimize=True)
    print("cropped", target_stem, (left, top, right, bottom))


for source, target in (
    ("nc05_通道冗余结构", "fig-nc-redundancy"),
    ("nc03_工况主导度", "fig-nc-conditioning"),
    ("nc01_飞行包线与航段", "fig-nc-envelope"),
    ("nc02_退化与故障注入", "fig-nc-degradation"),
):
    crop_nc(source, target)
