# -*- coding: utf-8 -*-
"""核对清晰化 PDF 的字体、文本与视觉版面；生成新旧并排联系表。"""
from __future__ import annotations
import difflib
import json
import re
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

P = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis")
F = P / "figures"
BASE = F / "clarity_2026-11-28"
G = BASE / "generated"
INV = json.loads((BASE / "inventory.json").read_text(encoding="utf-8-sig"))
TARGETS = {"2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "3-2", "5-1", "5-2", "5-7", "5-8", "5-9", "5-11"}


def norm(s):
    return re.sub(r"\s+", "", s).replace("−", "-").replace("–", "-")


def render(doc, width=860):
    p = doc[0]
    pix = p.get_pixmap(matrix=pymupdf.Matrix(width / p.rect.width, width / p.rect.width), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


records = []
pairs = []
for item in INV:
    if item["figure"] not in TARGETS:
        continue
    stem = Path(item["file"]).stem
    old_path, new_path = F / f"{stem}.pdf", G / f"{stem}.pdf"
    old, new = pymupdf.open(old_path), pymupdf.open(new_path)
    old_fonts = old[0].get_fonts(full=True)
    new_fonts = new[0].get_fonts(full=True)
    old_type3 = sum(1 for f in old_fonts if f[2] == "Type3")
    new_type3 = sum(1 for f in new_fonts if f[2] == "Type3")
    old_text, new_text = old[0].get_text("text"), new[0].get_text("text")
    ratio = difflib.SequenceMatcher(None, norm(old_text), norm(new_text)).ratio()
    rec = {
        "figure": item["figure"], "stem": stem,
        "old_type3": old_type3, "new_type3": new_type3,
        "new_font_types": sorted(set(f[2] for f in new_fonts)),
        "old_text_chars": len(norm(old_text)), "new_text_chars": len(norm(new_text)),
        "text_similarity": round(ratio, 6),
        "old_mm": [round(old[0].rect.width * 25.4 / 72, 2), round(old[0].rect.height * 25.4 / 72, 2)],
        "new_mm": [round(new[0].rect.width * 25.4 / 72, 2), round(new[0].rect.height * 25.4 / 72, 2)],
        "new_images": len(new[0].get_images(full=True)),
        "new_pdf_bytes": new_path.stat().st_size,
        "passed": new_type3 == 0 and len(new_text.strip()) > 0,
    }
    records.append(rec)
    pairs.append((item["figure"], render(old), render(new)))
    old.close(); new.close()

(BASE / "validation.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 24)
except Exception:
    font = ImageFont.load_default()

for si in range(0, len(pairs), 4):
    subset = pairs[si:si + 4]
    rows = []
    for label, old_im, new_im in subset:
        cell_h = max(old_im.height, new_im.height) + 48
        row = Image.new("RGB", (1760, cell_h), "white")
        d = ImageDraw.Draw(row)
        d.text((12, 8), f"Fig. {label}   OLD", fill="#A33", font=font)
        d.text((892, 8), f"Fig. {label}   NEW / TrueType", fill="#276749", font=font)
        row.paste(old_im, (10, 42))
        row.paste(new_im, (890, 42))
        d.line((879, 0, 879, cell_h), fill="#BBBBBB", width=2)
        rows.append(row)
    sheet = Image.new("RGB", (1760, sum(r.height for r in rows) + 12 * (len(rows) - 1)), "#D8D8D8")
    y = 0
    for row in rows:
        sheet.paste(row, (0, y)); y += row.height + 12
    sheet.save(BASE / f"compare_{si // 4 + 1}.png", optimize=True)

print(json.dumps(records, ensure_ascii=False, indent=2))
print("ALL_PASSED", all(r["passed"] for r in records))
