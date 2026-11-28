# -*- coding: utf-8 -*-
"""按 LaTeX 实际插入宽度计算 PDF 图内文字的有效字号。"""
from pathlib import Path
import json
import re
import statistics
import pymupdf

P = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis")
TEX = P / "yanputhesis-sample.tex"
OUT = Path(__file__).resolve().parent
text = TEX.read_text(encoding="utf-8")
pat = re.compile(r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]+)\}.*?\\caption\{(.*?)\}\s*\\label\{([^}]+)\}", re.S)
rows = []
for opts, rel, caption, label in pat.findall(text):
    m = re.search(r"width=([0-9.]+)cm", opts)
    width_cm = float(m.group(1)) if m else None
    path = P / rel
    rec = {"label": label, "file": rel, "width_cm": width_cm, "caption": caption}
    if path.suffix.lower() == ".pdf":
        doc = pymupdf.open(path)
        page = doc[0]
        spans = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("text", "").strip():
                        spans.append(span)
        scale = (width_cm * 72 / 2.54) / page.rect.width if width_cm else 1.0
        sizes = [s["size"] * scale for s in spans]
        rec.update({
            "native_mm": [round(page.rect.width * 25.4 / 72, 2), round(page.rect.height * 25.4 / 72, 2)],
            "scale": round(scale, 4),
            "span_count": len(spans),
            "effective_min": round(min(sizes), 2) if sizes else None,
            "effective_p10": round(statistics.quantiles(sizes, n=10)[0], 2) if len(sizes) >= 10 else None,
            "effective_median": round(statistics.median(sizes), 2) if sizes else None,
            "effective_max": round(max(sizes), 2) if sizes else None,
            "fonts": sorted(set(s["font"] for s in spans)),
            "text": page.get_text("text", sort=True),
        })
        doc.close()
    else:
        im = pymupdf.open(path)
        rec["raster"] = True
        im.close()
    rows.append(rec)
(OUT / "text_style_audit.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
for r in rows:
    if r.get("raster"):
        print(f"{r['label']:32s}  PNG  width={r['width_cm']} cm")
    else:
        print(f"{r['label']:32s} width={r['width_cm']:>4}cm native={r['native_mm'][0]:>6}mm scale={r['scale']:.3f} eff(min/med/max)={r['effective_min']}/{r['effective_median']}/{r['effective_max']} pt")
