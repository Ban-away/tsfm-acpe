# -*- coding: utf-8 -*-
"""Codex19:30①CPU跨轮RNG回放逐项相同自测（DS04 456 pos440/G4 42 pos605两例）。
完整NumPy元组(MT19937+key+pos+has_gauss+cached_gauss)+Python getstate保存→恢复→下一轮排列逐项相同;
部分key数组(遗漏pos)回放→下一轮排列不同(反例)。"""
import numpy as np, random, json
def np_full():
    st = np.random.get_state()
    return {"algo": st[0], "key": st[1].tolist(), "pos": int(st[2]), "has_gauss": int(st[3]), "cached_gauss": float(st[4])}
def np_restore_full(s):
    np.random.set_state((s["algo"], np.array(s["key"], dtype=np.uint32), s["pos"], s["has_gauss"], s["cached_gauss"]))
def np_restore_partial(key):
    # 反例：仅还原key数组到同种子新实例（pos重置624）
    st = np.random.get_state()
    np.random.set_state((st[0], np.array(key, dtype=np.uint32), st[2], st[3], st[4]))
results = []
for seed, n, name in [(456, 2089, "DS04_456"), (42, 1715, "G4_42")]:
    # 原始跨轮
    np.random.seed(seed); random.seed(seed)
    perm1 = np.random.permutation(n)
    snap = np_full(); pos_after = np.random.get_state()[2]
    perm2 = np.random.permutation(n)
    # 完整回放：新实例同种子→perm1→恢复完整态→perm2'
    np.random.seed(seed); random.seed(seed)
    perm1r = np.random.permutation(n)
    np_restore_full(snap)
    perm2r = np.random.permutation(n)
    full_match = np.array_equal(perm2, perm2r)
    results.append((f"{name}_full_replay_identical", full_match, f"pos_after_perm1={pos_after} 下一轮排列逐项相同={full_match}"))
    # 部分key回放反例：同种子新实例(fresh pos624,未permutation)→仅还原key数组(pos保持fresh624非原440)→perm2''
    np.random.seed(seed); random.seed(seed)   # 新实例fresh pos=624
    st_fresh = np.random.get_state()
    np.random.set_state((st_fresh[0], np.array(snap["key"], dtype=np.uint32), st_fresh[2], st_fresh[3], st_fresh[4]))
    perm2p = np.random.permutation(n)
    partial_diff = not np.array_equal(perm2, perm2p)
    results.append((f"{name}_partial_key_replay_differs", partial_diff, f"部分key遗漏pos(fresh{st_fresh[2]}≠原{pos_after})回放排列不同={partial_diff}（反例证完整元组必要）"))
    # perm1逐项相同（同种子首轮）
    results.append((f"{name}_perm1_same_seed", np.array_equal(perm1, perm1r), "同种子首轮排列一致"))
# Python RNG完整getstate回放
random.seed(456)
_ = [random.random() for _ in range(100)]
pst = random.getstate()
nxt = [random.random() for _ in range(5)]
random.seed(456); _ = [random.random() for _ in range(100)]
random.setstate(pst)
nxt_r = [random.random() for _ in range(5)]
results.append(("python_full_getstate_replay", nxt == nxt_r, "Python完整getstate回放逐项相同"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("RNG_REPLAY_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
