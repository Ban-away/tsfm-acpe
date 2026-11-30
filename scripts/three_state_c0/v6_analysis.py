import numpy as np
d = np.load("/root/autodl-tmp/code/runs/attn_eval_data.npz", allow_pickle=True)
sq = d["test_sq_sensor"]; y = d["test_y"]; yl = d["test_yl"]; scores = d["test_scores_max"]
val_thr = np.percentile(d["val_scores_max"], 99)
print(f"N-CMAPSS: 总窗{len(y)} 健康{(~y).sum()} 早段{(y&~yl).sum()} 晚段{yl.sum()}")
ch_thr = np.percentile(sq[~y], 99, axis=0)
high = sq > ch_thr
def persist_mask(high, k):
    m = np.zeros(high.shape[0], bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): m[i:i+k] = True
    return m
spatial3 = high.sum(axis=1) >= 3
persist2 = persist_mask(high, 2)
combined = persist2 | spatial3
print("\n=== V6 突变判据在N-CMAPSS各段的触发率(保渐变关键) ===")
for name, mask in [("健康段", ~y), ("早段退化", y&~yl), ("晚段退化", yl)]:
    n = mask.sum()
    print(f"{name}(n{n}): 持续2触发{persist2[mask].mean():.3f} 空间3触发{spatial3[mask].mean():.3f} 组合触发{combined[mask].mean():.3f}")
print("\n=== 渐变分支(现有max+P99)健康误报 vs 突变分支新增 ===")
grad_alarm = scores >= val_thr
grad_fpr = grad_alarm[~y].mean()
# 突变分支新增的误报(渐变未报但突变报的健康窗)
new_fa = combined & ~grad_alarm & ~y
print(f"渐变分支健康误报率: {grad_fpr:.3f}")
print(f"突变分支新增健康误报窗数: {new_fa.sum()} (占健康{new_fa.sum()/(~y).sum():.4f})")
print(f"组合后总健康误报率: {(grad_alarm|combined)[~y].mean():.3f}")
print("\n=== 突变分支对晚段退化的额外检出(渐变漏报但突变抓到) ===")
grad_miss = yl & ~grad_alarm
extra = combined & grad_miss
print(f"晚段渐变漏报窗: {grad_miss.sum()}, 突变分支额外抓到: {extra.sum()}")
