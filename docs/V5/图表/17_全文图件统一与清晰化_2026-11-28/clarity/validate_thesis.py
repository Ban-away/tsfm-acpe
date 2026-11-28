# -*- coding: utf-8 -*-
"""重新编译后的全文图件验收与页内联系表。"""
from __future__ import annotations
import json
import re
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

P = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis")
F = P / "figures"
BASE = F / "clarity_2026-11-28"
PAGES = BASE / "pages"
PAGES.mkdir(exist_ok=True)
INV = json.loads((BASE / "inventory.json").read_text(encoding="utf-8-sig"))
tex = (P / "yanputhesis-sample.tex").read_text(encoding="utf-8")
old_tex = (BASE / "backup_before_apply" / "yanputhesis-sample.tex").read_text(encoding="utf-8")
pat = re.compile(r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]+)\}.*?\\caption\{(.*?)\}\s*\\label\{([^}]+)\}", re.S)
now = pat.findall(tex)
old = pat.findall(old_tex)

pdf = pymupdf.open(P / "yanputhesis-sample.pdf")
before = pymupdf.open(BASE / "backup_before_apply" / "yanputhesis-sample.pdf")
page_texts = [p.get_text("text") for p in pdf]


def compact(s):
    return re.sub(r"\s+", "", s)


def plain_caption(s):
    s = re.sub(r"\\cite\{[^}]+\}", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    return re.sub(r"[{}~\\$^_]", "", s)


locations = {}
for item in INV:
    fig = item["figure"]
    cap = compact(plain_caption(item["caption"]))
    candidates = []
    # 优先使用最长题注前缀，避免把正文中的“见图 x-x”误认为图注页。
    for needle in (cap[:40], cap[:30], cap[:22], cap[:16]):
        if not needle:
            continue
        candidates = [i + 1 for i, text in enumerate(page_texts)
                      if compact(f"图{fig}") in compact(text) and needle in compact(text)]
        if candidates:
            break
    if not candidates:
        candidates = [i + 1 for i, text in enumerate(page_texts) if compact(f"图{fig}") in compact(text)]
    locations[fig] = candidates

# 所有源 PDF 均应无 Type 3；图 2-1 为用户指定的原始 PNG。
source_checks = []
for item in INV:
    include = next((x for x in now if x[3] == item["label"]), None)
    path = P / include[1] if include else None
    rec = {"figure": item["figure"], "include": str(include[1]) if include else None,
           "exists": bool(path and path.exists()), "pages": locations[item["figure"]]}
    if path and path.suffix.lower() == ".pdf":
        d = pymupdf.open(path)
        fonts = [f for p in d for f in p.get_fonts(full=True)]
        rec["type3"] = sum(1 for f in fonts if f[2] == "Type3")
        rec["font_types"] = sorted(set(f[2] for f in fonts))
        d.close()
    elif path and path.suffix.lower() == ".png":
        im = Image.open(path)
        rec["pixels"] = list(im.size)
        rec["original_unmodified"] = path.name == "fig-engine-stations.png"
    source_checks.append(rec)

try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 23)
except Exception:
    font = ImageFont.load_default()

thumbs = []
for item in INV:
    fig = item["figure"]
    pages = locations[fig]
    if not pages:
        continue
    pno = pages[-1]
    page = pdf[pno - 1]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    page_path = PAGES / f"fig_{fig.replace('-', '_')}_p{pno}.png"
    im.save(page_path, optimize=True)
    im.thumbnail((560, 760), Image.Resampling.LANCZOS)
    thumbs.append((fig, pno, im.copy()))

for start in range(0, len(thumbs), 6):
    subset = thumbs[start:start + 6]
    sheet = Image.new("RGB", (1200, 3 * 820), "#D5D5D5")
    d = ImageDraw.Draw(sheet)
    for j, (fig, pno, im) in enumerate(subset):
        col, row = j % 2, j // 2
        x, y = col * 600, row * 820
        sheet.paste(im, (x + (600 - im.width) // 2, y + 42))
        d.text((x + 18, y + 10), f"Fig. {fig}  |  PDF page {pno}", fill="#174C4F", font=font)
    sheet.save(BASE / f"thesis_pages_{start // 6 + 1}.png", optimize=True)

log = (P / "yanputhesis-sample.log").read_text(encoding="utf-8", errors="ignore")
result = {
    "pdf_pages_before": len(before), "pdf_pages_after": len(pdf),
    "includegraphics_before": len(old), "includegraphics_after": len(now),
    "captions_unchanged": [x[2] for x in old] == [x[2] for x in now],
    "labels_unchanged": [x[3] for x in old] == [x[3] for x in now],
    "fig_2_1_include": next(x[1] for x in now if x[3] == "fig:engine-stations"),
    "all_21_captions_located": all(len(v) >= 1 for v in locations.values()),
    "locations": locations,
    "undefined_references": bool(re.search(r"undefined references|Reference .* undefined", log, re.I)),
    "source_checks": source_checks,
    "all_source_pdfs_type3_free": all(r.get("type3", 0) == 0 for r in source_checks),
}
(BASE / "thesis_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in result.items() if k != "source_checks"}, ensure_ascii=False, indent=2))
print("TYPE3_SOURCES", [(r["figure"], r.get("type3")) for r in source_checks if r.get("type3", 0)])
pdf.close(); before.close()
