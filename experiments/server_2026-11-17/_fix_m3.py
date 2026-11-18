# -*- coding: utf-8 -*-
"""修复 MetroPT-3 切分：时间序 70/15/15 使 test 段纯窗率为 0（0/3791）。

改为 15 段交替分配（k%3 -> split），段末去掉 8 窗（W-STR=540 点重叠，跨段必泄漏）。
同时给 e5_m3_arms.py 打两个补丁：
  1) 新增 --wins 参数，可指向 alt 切分文件
  2) 注入抽样在 pure_te 为空时回退到全体 te，避免 np.concatenate 空列表崩溃
"""
import json
import shutil

import numpy as np

HERE = "/root/autodl-tmp/data/MetroPT-3"
SRC = "/root/autodl-tmp/e5_m3_arms.py"
GUARD = 8
K = 15

w = np.load(f"{HERE}/metropt3_windows.npz", allow_pickle=True)
starts, purity = w["starts"], w["purity"]
n = len(starts)
seg = n // K
split = np.full(n, -1, np.int8)
for k in range(K):
    a = k * seg
    b = (k + 1) * seg if k < K - 1 else n
    b2 = (b - GUARD) if b < n else b
    split[a:b2] = k % 3

print(f"windows={n} seg={seg} guard={GUARD}")
rows = {}
for t in range(3):
    ix = np.flatnonzero(split == t)
    p = purity[ix]
    rows[t] = {"n": int(len(ix)), "pure": int((p >= 0.95).sum()),
               "pure_rate": round(float((p >= 0.95).mean()), 4)}
    print(f"split{t} n={len(ix)} pure={rows[t]['pure']} ({100*rows[t]['pure_rate']:.1f}%)")
assert rows[2]["pure"] > 100, "test 纯窗仍不足"
assert rows[1]["pure"] > 100, "val 纯窗仍不足"

np.savez_compressed(f"{HERE}/metropt3_windows_alt.npz",
                    starts=starts, split=split, purity=purity)
with open(f"{HERE}/metropt3_split_alt.json", "w", encoding="utf-8") as f:
    json.dump({"K": K, "guard": GUARD, "splits": rows}, f, ensure_ascii=False, indent=1)
print("ALT_SAVED")

s = open(SRC, encoding="utf-8").read()
if "--wins" in s:
    print("ALREADY_PATCHED")
else:
    a1 = 'ap.add_argument("--out", type=str, default="")'
    n1 = a1 + '\nap.add_argument("--wins", type=str, default="")'
    a2 = 'WINS = f"{HERE}/metropt3_windows.npz"'
    n2 = 'WINS = args.wins or f"{HERE}/metropt3_windows.npz"'
    a3 = "sub = pure_te[:: max(1, len(pure_te) // 200)][:200]"
    n3 = ("pool = pure_te if len(pure_te) else te\n"
          "sub = pool[:: max(1, len(pool) // 200)][:200]")
    for a in (a1, a2, a3):
        assert a in s, f"锚点缺失: {a[:40]}"
    shutil.copy2(SRC, SRC + ".bak")
    s = s.replace(a1, n1).replace(a2, n2).replace(a3, n3)
    open(SRC, "w", encoding="utf-8").write(s)
    print("PATCHED")

chk = open(SRC, encoding="utf-8").read()
print("check --wins:", 'ap.add_argument("--wins"' in chk)
print("check WINS  :", "WINS = args.wins or" in chk)
print("check pool  :", "pool = pure_te if len(pure_te) else te" in chk)
