# -*- coding: utf-8 -*-
"""t10: G1 支路贡献图 —— 只读 g1_summary_recomputed.json（最终统计文件），不手工填数。
输出: ../G1_film_branch/figures/g1_branch_contribution.{png,pdf}
(a) 四臂逐种子 paper5_full@max_P99 + mean±std(ddof1)；(b) F1/F1aux 配对均值差与逐种子差值（未舍入），标注Holm p。
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "g1_summary_recomputed.json"), encoding="utf-8"))
OUT = os.path.abspath(os.path.join(HERE, "..", "G1_film_branch", "figures"))
os.makedirs(OUT, exist_ok=True)
SEEDS = S["seeds"]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ARMS = ["full", "scale", "shift", "no"]
LABELS = {"full": "full FiLM\n(双支路, 640参数)", "scale": "scale-only\n(仅缩放, 320参数)",
          "shift": "shift-only\n(仅平移, 320参数)", "no": "no FiLM\n(无调制, 0参数)"}
COLORS = {"full": "#1f77b4", "scale": "#ff7f0e", "shift": "#2ca02c", "no": "#7f7f7f"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})

# ---- (a) 逐种子 + mean±std(ddof1)
rng = np.random.default_rng(0)
for i, a in enumerate(ARMS):
    st = S["arms"][a]["paper5_full"]
    vals = {s: st["per_seed"][str(s)] for s in SEEDS}
    ok = [v for v in vals.values() if isinstance(v, float)]
    xs = i + rng.uniform(-0.13, 0.13, len(ok))
    ax1.scatter(xs, ok, s=26, color=COLORS[a], alpha=0.85, zorder=3,
                label=f"{a} (n={st['n_available']})")
    ax1.errorbar(i, st["mean"], yerr=st["std_sample_ddof1"], fmt="_", ms=14, mew=2,
                 color="black", ecolor="black", capsize=5, zorder=4)
    div = [s for s, v in vals.items() if not isinstance(v, float)]
    for s in div:
        ax1.annotate(f"s{s} 发散", (i, 0.855), ha="center", va="bottom", fontsize=7.5, color="#b22222")
ax1.set_xticks(range(len(ARMS)))
ax1.set_xticklabels([LABELS[a] for a in ARMS], fontsize=8.5)
ax1.set_ylabel("paper5_full @ max_P99")
ax1.set_ylim(0.85, 0.95)
ax1.set_title("(a) 四臂逐种子得分（横线=均值，误差棒=样本std, ddof=1）", fontsize=9.5)
ax1.grid(axis="y", alpha=0.3)
ax1.legend(fontsize=7.5, loc="upper right", framealpha=0.9)

# ---- (b) 配对差（a−b），逐种子差值点 + 均值差棒
tests = S["tests"]["F1"] + S["tests"]["F1aux"]
pos = [0, 1, 2, 3.7, 4.7, 5.7]
for x, c in zip(pos, tests):
    diffs = list(c["per_seed_diff"].values())
    sig = c.get("significant_holm_0.05")
    col = "#b22222" if sig else "#4a6fa5"
    ax2.scatter(x + rng.uniform(-0.10, 0.10, len(diffs)), diffs, s=22, color=col, alpha=0.65, zorder=3)
    ax2.errorbar(x, c["mean_diff"], yerr=c["std_diff_ddof1"], fmt="o", ms=6,
                 color=col, ecolor=col, capsize=4, zorder=4)
    ph = c.get("p_holm")
    txt = f"n={c['n']}\np_Holm={ph:.3g}" if ph is not None else f"n={c['n']}"
    if sig:
        txt += "\n显著"
    ax2.annotate(txt, (x, 0.032), ha="center", va="bottom", fontsize=7.5, color=col)
ax2.axhline(0, color="black", lw=0.8)
ax2.axvline(3.0, color="gray", lw=0.8, ls="--")
ax2.text(1.0, -0.062, "F1 主族（Holm3）", ha="center", fontsize=9)
ax2.text(4.7, -0.062, "F1aux 辅助族（Holm3）", ha="center", fontsize=9)
names = {"full": "full", "scale": "scale", "shift": "shift", "no": "no"}
ax2.set_xticks(pos)
ax2.set_xticklabels([f"{names[c['a']]}−{names[c['b']]}" for c in tests], fontsize=8.5)
ax2.set_ylabel("配对差值（同seed, a−b, 未舍入）")
ax2.set_ylim(-0.068, 0.048)
ax2.set_title("(b) 配对均值差±差std与逐种子差值（点）；红=Holm显著(α=0.05)", fontsize=9.5)
ax2.grid(axis="y", alpha=0.3)

fig.suptitle("G1 FiLM 支路贡献（DS02 主协议, 5种子；发散种子listwise剔除：shift s42、no s456[BS64补跑]）",
             fontsize=10.5, y=1.00)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(OUT, "g1_branch_contribution.png"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "g1_branch_contribution.pdf"), bbox_inches="tight")
print("saved:", os.path.join(OUT, "g1_branch_contribution.png"))
print("saved:", os.path.join(OUT, "g1_branch_contribution.pdf"))