# -*- coding: utf-8 -*-
"""把 _s13.md 追加到方案文档末尾，并对第 12 节的两处过时表述做定点修正（幂等）。"""
import io, os, sys

DOC = "/root/autodl-tmp/code/docs/v14_final/混合工况处理_分布条件与MoC重构_改进方案.md"
SEC = "/root/autodl-tmp/_s13.md"

txt = io.open(DOC, encoding="utf-8").read()
add = io.open(SEC, encoding="utf-8").read()

patches = [
    ("| 均值 | +0.0314 | **+0.1360** | +0.0464 | +0.0875 | — |",
     "| 均值（2 seed） | +0.0314 | **+0.1360** | +0.0464 | +0.0875 | — |\n"
     "| 基线 5 seed 均值（13.5 节补算） | +0.0388（std 0.0194, 5/5 正） | +0.1360（2 seed） | +0.0518 | +0.0875 | — |"),
    ("**+0.136（约 4.3 倍）**",
     "**+0.136（2-seed 均值约 4.3 倍；5-seed 基线重算为 3.5 倍且含选点规则混杂，见 13.5）**"),
]

n = 0
for old, new in patches:
    if new in txt:
        print("SKIP already patched:", old[:24]); continue
    if old in txt:
        txt = txt.replace(old, new, 1); n += 1
        print("PATCHED:", old[:40])
    else:
        print("MISS:", old[:40])

if "## 13. 格内归一化的归因矩阵" not in txt:
    txt = txt.rstrip("\n") + "\n" + add
    print("APPENDED section 13")
else:
    print("SKIP section 13 already present")

io.open(DOC, "w", encoding="utf-8").write(txt)
print("doc chars:", len(txt), "patches:", n)
