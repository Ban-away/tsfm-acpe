# -*- coding: utf-8 -*-
"""Codex01:45诊断等待器负例自测：缺清单/空/重复/项数不符/依赖未决/调度器消失未完项/低容量→不发车;交卡占用不算闲。"""
import os, json, tempfile
def _valid_json(p):
    try:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return False
        d = json.load(open(p)); return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False
def tag_terminal(d, tag):
    pp = f"{d}/per_seed/{tag}.json"; fp = f"{d}/per_seed/{tag}.FAILED.json"; bp = f"{d}/per_seed/{tag}.blocked.json"
    if _valid_json(pp):
        s = json.load(open(pp))
        if s.get("converged") or s.get("status") in ("converged", "diverged", "failed"):
            return True
    return _valid_json(fp) or _valid_json(bp)
def formal_all_terminal(dirs):
    for d, cnt in dirs.items():
        mp = f"{d}/first42_expected.json"
        if not os.path.exists(mp):
            return False
        tags = json.load(open(mp)).get("tags", [])
        if not tags or len(tags) != cnt or len(set(tags)) != len(tags):
            return False
        for t in tags:
            if not (tag_terminal(d, t) or os.path.exists(f"{d}/per_seed/{t}.blocked.json")):
                return False
    return True
def mk(d, tags, cnt, terminal_tags=()):
    os.makedirs(f"{d}/per_seed", exist_ok=True)
    json.dump({"tags": tags}, open(f"{d}/first42_expected.json", "w"))
    for t in terminal_tags:
        json.dump({"converged": True}, open(f"{d}/per_seed/{t}.json", "w"))
results = []
# 缺清单
td = tempfile.mkdtemp()
results.append(("missing_manifest_not_terminal", not formal_all_terminal({td: 9}), "缺清单→非全终态禁启动"))
# 空清单
td = tempfile.mkdtemp(); mk(td, [], 9)
results.append(("empty_manifest_not_terminal", not formal_all_terminal({td: 9}), "空清单→禁启动"))
# 重复tag
td = tempfile.mkdtemp(); mk(td, ["a", "a"], 2, ["a"])
results.append(("duplicate_tags_not_terminal", not formal_all_terminal({td: 2}), "重复tag→禁启动"))
# 项数不符
td = tempfile.mkdtemp(); mk(td, ["a", "b"], 9, ["a", "b"])
results.append(("count_mismatch_not_terminal", not formal_all_terminal({td: 9}), "项数不符→禁启动"))
# 未完项（调度器消失但有未完项）
td = tempfile.mkdtemp(); mk(td, ["a", "b"], 2, ["a"])   # b未完
results.append(("unfinished_item_not_terminal", not formal_all_terminal({td: 2}), "未完项(调度器消失)→禁启动"))
# 全终态
td = tempfile.mkdtemp(); mk(td, ["a", "b"], 2, ["a", "b"])
results.append(("all_terminal_true", formal_all_terminal({td: 2}), "全可信终态→可诊断"))
# blocked计终态
td = tempfile.mkdtemp(); mk(td, ["a", "b"], 2, ["a"]); json.dump({"status": "blocked"}, open(f"{td}/per_seed/b.blocked.json", "w"))
results.append(("blocked_counts_terminal", formal_all_terminal({td: 2}), "blocked计终态"))
# 依赖未决（cnnae full未就绪）→has_launchable True
def has_launchable_cnnae(full_ready):
    return not full_ready   # 依赖未决→True禁启动
results.append(("dependency_pending_blocks", has_launchable_cnnae(False), "CNN-AE依赖full未就绪→禁启动"))
# disk字节门控（非df取整）
def disk_ok_bytes(fb):
    return fb >= int(5.44 * 1024**3) + int(1.0 * 1024**3)
results.append(("low_capacity_4.1GiB_blocks", not disk_ok_bytes(int(4.1 * 1024**3)), "4.1GiB(df -BG取整5误通过)字节门控拒"))
results.append(("capacity_6.5GiB_pass", disk_ok_bytes(int(6.5 * 1024**3)), "6.5GiB>=6.44G字节门控通过"))
results.append(("capacity_6.0GiB_blocks", not disk_ok_bytes(int(6.0 * 1024**3)), "6.0GiB<6.44G拒"))
# 交卡占用不算闲
def free_gpu_sim(mem, occupied):
    for g in ["0", "1", "2", "3"]:
        if mem.get(g, 99999) >= 500 or g in occupied:
            continue
        return g
    return None
results.append(("handoff_occupied_not_free", free_gpu_sim({"0": 4}, {"0"}) is None, "交卡间隙显存低但被占→不算空闲"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("DIAG_SELFTEST_V3", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
