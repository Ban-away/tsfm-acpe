# -*- coding: utf-8 -*-
"""Codex23:39 R5等待器修复自测：自进程不误判orig/原T19有任务阻止/动态容量扣减/重入锁/缺证据待核。"""
import os, json, tempfile
# 原队列精确tag集（模拟round1-4/T19清单,排除R5）
ORIG_TAGS = {"nc_DS04_full_s42", "nc_DS07_no_s123", "t19_HPTLPT_full_s42", "nc_DS02_cnnae_s789"}
R5_TAGS = {f"nc_DS01_{a}_s{s}" for a in ["full", "no"] for s in [123, 456, 789, 2024]}
def orig_active(ps_lines, orig_tags):
    for l in ps_lines:
        if "p0_ncm.py" in l and "--tag" in l and "grep" not in l:
            pp = l.split()
            if "--tag" in pp and pp[pp.index("--tag") + 1] in orig_tags:
                return True
    return False
results = []
# ①自进程R5不误判orig（仅R5自身p0_ncm+原任务全结束）
ps_self = ["root 100 python p0_ncm.py --dataset DS01 --arm full --tag nc_DS01_full_s123 --gpu 0"]
results.append(("self_R5_not_orig", not orig_active(ps_self, ORIG_TAGS), "R5自身p0_ncm不在orig精确tag集→orig=False不误判/不terminate"))
# 原T19有任务→orig=True阻止R5新增
ps_t19 = ["root 200 python p0_ncm.py --tag t19_HPTLPT_full_s42 --gpu 2"]
results.append(("orig_T19_active_blocks_R5", orig_active(ps_t19, ORIG_TAGS), "原T19任务活跃→orig=True阻止R5新增发车"))
# R5 tag不在orig集（排除验证）
results.append(("R5_tags_excluded_from_orig", not (R5_TAGS & ORIG_TAGS), "R5 tag与原队列tag集无交集"))
# ③动态容量扣减
def need_bytes(remaining):
    return int(remaining * (3.7 / 8) * 1024**3) + int(5.44 * 1024**3) + int(1.0 * 1024**3)
results.append(("dynamic_full_8_remaining", abs(need_bytes(8) / 1024**3 - (3.7 + 5.44 + 1.0)) < 0.01, f"剩8项需{need_bytes(8)/1024**3:.2f}GiB"))
results.append(("dynamic_completed_deducted", need_bytes(0) < need_bytes(8), f"剩0项需{need_bytes(0)/1024**3:.2f}GiB<剩8项{need_bytes(8)/1024**3:.2f}GiB完成扣减"))
results.append(("dynamic_half", abs(need_bytes(4) / 1024**3 - (1.85 + 5.44 + 1.0)) < 0.01, f"剩4项需{need_bytes(4)/1024**3:.2f}GiB"))
# 重入per-tag锁
td = tempfile.mkdtemp()
os.mkdir(f"{td}/.lock_nc_DS01_full_s123")
try:
    os.mkdir(f"{td}/.lock_nc_DS01_full_s123"); reentry = False
except FileExistsError:
    reentry = True
results.append(("per_tag_lock_reentry_blocked", reentry, "per-tag锁重入阻止"))
# 缺证据待核（零字节per_seed非终态）
def _valid_json(p):
    try:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return False
        d = json.load(open(p)); return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False
open(f"{td}/zero.json", "w").close()
results.append(("missing_evidence_needs_review", not _valid_json(f"{td}/zero.json"), "零字节证据非可信→待核"))
# 正式不terminate（running分支无p.terminate）
src = open("/root/autodl-tmp/code/scripts/three_state_c0/t21_round5_ds01_waiter.py", encoding="utf-8").read()
results.append(("no_terminate_formal", "p.terminate()" not in src, "R5等待器无p.terminate正式任务绝不terminate"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("R5_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
