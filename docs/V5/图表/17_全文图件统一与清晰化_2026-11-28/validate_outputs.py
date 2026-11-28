# -*- coding: utf-8 -*-
"""定位本轮修改图在最终论文中的页面，并生成验收联系表。"""
from pathlib import Path
import json
import re
import pymupdf
from PIL import Image, ImageDraw

P = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis")
OUT = Path(__file__).resolve().parent / "preview"
OUT.mkdir(exist_ok=True)
TARGETS = {
    "2-1": "双转子涡扇发动机结构",
    "2-2": "十四通道的物理类型构成",
    "2-3": "通道与工况变量的相关性",
    "2-4": "传感信号中工况与退化的量级对比",
    "2-5": "燃机典型退化形式的传导路径",
    "2-6": "DS01子集的飞行剖面与机组规模",
    "2-7": "退化轨迹与故障注入",
    "3-2": "五个随机种子的综合得分",
    "5-1": "训练轮数与学习率预热",
    "5-2": "阈值百分位与窗口分数聚合方式",
    "5-7": "Chronos-FiLM消融与校准对照",
    "5-8": "配对一致性、噪声鲁棒性与动态增益汇总",
    "5-9": "3W跨领域过渡态对照",
    "5-10": "u20机组十四通道重构误差",
    "5-11": "四台测试机组的分数轨迹",
}

doc = pymupdf.open(P / "yanputhesis-sample.pdf")
pages = []
texts = []
for i, page in enumerate(doc):
    text = re.sub(r"\s+", "", page.get_text("text", sort=True))
    texts.append(text)
    for num, phrase in TARGETS.items():
        if re.sub(r"\s+", "", phrase) in text and f"图{num}" in text:
            pages.append((num, i))

mapping = {}
for num, i in pages:
    mapping[num] = i + 1
    pix = doc[i].get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False)
    pix.save(OUT / f"fig{num}_page{i+1}.png")

for group, nums in enumerate((
    ("2-1", "2-2", "2-3", "2-4"),
    ("2-5", "2-6", "2-7", "3-2"),
    ("5-1", "5-2", "5-7", "5-8"),
    ("5-9", "5-10", "5-11"),
), 1):
    imgs = []
    for num in nums:
        if num not in mapping:
            continue
        im = Image.open(OUT / f"fig{num}_page{mapping[num]}.png").convert("RGB")
        canvas = Image.new("RGB", (im.width, im.height + 34), "white")
        canvas.paste(im, (0, 34))
        ImageDraw.Draw(canvas).text((12, 10), f"Figure {num} / PDF page {mapping[num]}", fill="black")
        imgs.append(canvas)
    if not imgs:
        continue
    w = max(im.width for im in imgs)
    h = max(im.height for im in imgs)
    sheet = Image.new("RGB", (w * 2, h * ((len(imgs) + 1) // 2)), "#DDDDDD")
    for j, im in enumerate(imgs):
        sheet.paste(im, ((j % 2) * w, (j // 2) * h))
    sheet.save(OUT / f"contact_{group}.png", optimize=True)

(OUT / "page_map.json").write_text(json.dumps({
    "page_count": doc.page_count, "figure_pages": mapping,
    "missing": sorted(set(TARGETS) - set(mapping)),
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"pages": doc.page_count, "figures": mapping,
                  "missing": sorted(set(TARGETS) - set(mapping))}, ensure_ascii=False, indent=2))
doc.close()
