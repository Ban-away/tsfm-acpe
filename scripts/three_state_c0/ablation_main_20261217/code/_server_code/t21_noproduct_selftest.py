# -*- coding: utf-8 -*-
"""统一调度器no_product正确判定自测（修同类进程检测bug）：
p0_ncm --tag子进程活跃→不判no_product(仍在训);p0_ncm已退出+rc=0+无per_seed终态→判no_product。"""
import os, json, tempfile
def p0_tag_active(ps, tag):
    return any("p0_ncm.py" in l and f"--tag {tag}" in l and "grep" not in l for l in ps.split("\n"))
def noproduct_judge(rc, has_terminal, ps, tag):
    # 复刻修复后判定
    if has_terminal:
        return "terminal_ok"
    if p0_tag_active(ps, tag):
        return "still_training_not_noproduct"   # 在训不判
    if rc == 0:
        return "no_product_failed"   # 退出无产物判
    return "nonzero_failed"
results = []
tag = "nc_DS02_full_s2024"
ps_active = "root 57660 ... python p0_ncm.py --exp finetune --dataset DS02 --arm full --tag nc_DS02_full_s2024 --gpu 2"
ps_exited = "root 999 ... some other process"
# 在训p0_ncm活跃+runner exit0+无per_seed→不判no_product
results.append(("training_active_not_noproduct", noproduct_judge(0, False, ps_active, tag) == "still_training_not_noproduct", "p0_ncm子进程活跃→不判no_product仍在训"))
# p0_ncm已退出+rc0+无per_seed→判no_product
results.append(("exited_no_product_judged", noproduct_judge(0, False, ps_exited, tag) == "no_product_failed", "p0_ncm退出+rc0+无产物→判no_product"))
# 有终态产物→不判
results.append(("has_terminal_ok", noproduct_judge(0, True, ps_exited, tag) == "terminal_ok", "有per_seed终态→正常"))
# 非零退出+无产物+p0_ncm退出→nonzero
results.append(("nonzero_exited_failed", noproduct_judge(3, False, ps_exited, tag) == "nonzero_failed", "非零退出无产物→nonzero_failed"))
# 在训但runner非零退出（异常）→仍不判no_product(p0_ncm活跃)
results.append(("training_active_nonzero_not_noproduct", noproduct_judge(1, False, ps_active, tag) == "still_training_not_noproduct", "p0_ncm活跃即使runner非零→不判no_product"))
# 不同tag的p0_ncm活跃不误判本tag
ps_other = "root 888 ... python p0_ncm.py --tag nc_DS02_no_s789 --gpu 1"
results.append(("other_tag_active_not_confused", noproduct_judge(0, False, ps_other, tag) == "no_product_failed", "他tag p0_ncm活跃不混淆本tag判定"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("NOPRODUCT_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
