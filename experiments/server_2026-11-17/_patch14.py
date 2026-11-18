# -*- coding: utf-8 -*-
"""把 _s14.md 追加到方案文档末尾，并在 13.5 处加一行指向第 14 节的修正说明（幂等）。"""
import io

DOC = "/root/autodl-tmp/code/docs/v14_final/混合工况处理_分布条件与MoC重构_改进方案.md"
SEC = "/root/autodl-tmp/_s14.md"

txt = io.open(DOC, encoding="utf-8").read()
add = io.open(SEC, encoding="utf-8").read()

patches = [
    ("- 绝对水平不变：cond 下 A 臂仅高于零能力下限 0.042–0.047（几乎丧失判别力），D 臂仍高出 0.152–0.157。",
     "- 绝对水平不变：cond 下 A 臂仅高于零能力下限 0.042–0.047（几乎丧失判别力），D 臂仍高出 0.152–0.157。\n"
     "- **【2026-11-12 20:45 修正，见第 14 节】** A 臂 s456 cond 落地后，3 个对称配对 seed 显示：免阈值 auc_full 通道的\n"
     "  D−A 差为 +0.0471 → +0.0836（**1.77×**），综合分通道才是 3.93×。本节 3.5× 与第 12 节 4.3× 均降级为历史口径，\n"
     "  正文效应量改用 1.77×。"),
]

for old, new in patches:
    if "【2026-11-12 20:45 修正，见第 14 节】" in txt:
        print("SKIP already patched"); break
    if old in txt:
        txt = txt.replace(old, new, 1)
        print("PATCHED 13.5")
    else:
        print("MISS 13.5 anchor")

if "## 14. 对称 3 配对种子终版" not in txt:
    txt = txt.rstrip("\n") + "\n\n" + add
    print("APPENDED section 14")
else:
    print("SKIP section 14 already present")

io.open(DOC, "w", encoding="utf-8").write(txt)
print("doc chars:", len(txt))
