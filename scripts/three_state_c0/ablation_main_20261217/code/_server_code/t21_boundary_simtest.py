# -*- coding: utf-8 -*-
"""Codex16:38边界预防离线模拟（不改在跑PID44178/队列/在训）：
①CNN-AE依赖三态(full_ready成功→launch/full FAILED→blocked单列移出PENDING/未就绪→正常等待)。
②残锁/零退出无产物→标FAILED不静默重试。③CNN-AE入口许可一致性。"""
import os, json, tempfile, hashlib, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
R3 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round3_DS02"
results = []
# ① CNN-AE依赖三态模拟（修复后逻辑）
def cnnae_state(full_failed, full_ready):
    if full_failed:
        return "blocked"   # 依赖失败→blocked单列,移出PENDING
    if not full_ready:
        return "wait"      # 正常等待
    return "launch"
results.append(("cnnae_full_failed_blocked", cnnae_state(True, False) == "blocked", "blocked移出PENDING队尾可退出"))
results.append(("cnnae_full_ready_launch", cnnae_state(False, True) == "launch", "成功→launch"))
results.append(("cnnae_not_ready_wait", cnnae_state(False, False) == "wait", "未就绪→正常等待"))
# 模拟PENDING退出：CNN-AE blocked移出后PENDING可空
PENDING = [("cnnae", "nc_DS02_cnnae_s123")]
full_failed = True
for item in PENDING[:]:
    if cnnae_state(full_failed, False) == "blocked":
        PENDING.remove(item)
results.append(("pending_exit_after_blocked", len(PENDING) == 0, "blocked移出→PENDING空可退出"))
# ② 零退出无产物判定（修复后：rc==0但无终态产物→标FAILED不静默重试）
def zero_exit_judge(rc, has_product):
    if rc != 0 and not has_product:
        return "FAILED"
    if rc == 0 and not has_product:
        return "FAILED_no_product"   # 零退出无产物→FAILED(残锁循环防护)
    return "terminal_ok"
results.append(("zero_exit_no_product_failed", zero_exit_judge(0, False) == "FAILED_no_product", "零退出无产物→FAILED不静默重试"))
results.append(("nonzero_no_product_failed", zero_exit_judge(3, False) == "FAILED", "非零无产物→FAILED"))
results.append(("zero_exit_with_product_ok", zero_exit_judge(0, True) == "terminal_ok", "零退出有产物→正常"))
# 残锁模拟：锁存在但无产物→runner exit0,调度器判零退出无产物→FAILED(不循环重试)
td = tempfile.mkdtemp(); os.makedirs(f"{td}/per_seed")
os.mkdir(f"{td}/.lock_nc_DS02_full_s123")   # 残锁
lock_exit = 0   # runner锁存在exit0
has_prod = os.path.exists(f"{td}/per_seed/nc_DS02_full_s123.json")
results.append(("residual_lock_zero_exit_no_product", zero_exit_judge(lock_exit, has_prod) == "FAILED_no_product", "残锁exit0无产物→FAILED防循环"))
# ③ CNN-AE入口许可一致性
rel = json.load(open(f"{R3}/CODEX_RELEASED"))
p1a_sha = hashlib.sha256(open(f"{S}/p1a_cnnae.py", "rb").read()).hexdigest()
consist = (rel.get("task") == "t21_noncross" and "DS02" in rel.get("datasets", []) and "cnnae" in rel.get("arms", [])
           and rel.get("seeds") == [123, 456, 789, 2024] and rel.get("version") == "5f7c72a497b670d354c66438eedcc45de47376b5"
           and rel.get("p1a_cnnae_sha256") == p1a_sha == "331151bd7409a154a080b66d627d5b9cda9d81a1412894357bf80debcb7e9a39")
results.append(("cnnae_entry_license_consistent", consist, f"p1aSHA={p1a_sha[:12]} task/ds/arm/seeds/version匹配"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("T21_BOUNDARY_SIMTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
