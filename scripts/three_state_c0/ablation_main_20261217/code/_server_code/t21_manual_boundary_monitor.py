# -*- coding: utf-8 -*-
"""人工兜底边界监控（captain核可②,当前队列期间补在跑PID44178旧逻辑）：
①round3 DS02同种子full FAILED→手动标CNN-AE blocked.json单列(防永久continue)。
②残锁零退出无产物→手动判FAILED防循环(不清锁不抢卡,记录待自然退出)。
不动在跑PID44178/队列/在训。修复版下次调度器自然启动生效。"""
import os, sys, json, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
R3 = f"{BASE}/T21_noncross_round3_DS02"
SEEDS = [123, 456, 789, 2024]
def log(m):
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(f"{BASE}/manual_boundary_monitor.log", "a") as f:
        f.write(line + "\n")
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
handled_blocked = set(); handled_residual = set()
while True:
    ps = ps_aux()
    # ① CNN-AE依赖full失败→blocked单列
    for s in SEEDS:
        full_failed = f"{R3}/per_seed/nc_DS02_full_s{s}.FAILED.json"
        cnnae_tag = f"nc_DS02_cnnae_s{s}"
        bp = f"{R3}/per_seed/{cnnae_tag}.blocked.json"
        if os.path.exists(full_failed) and not os.path.exists(bp) and cnnae_tag not in handled_blocked:
            json.dump({"tag": cnnae_tag, "status": "blocked", "reason": "full_dependency_failed",
                       "manual_fallback": True, "time": time.strftime("%F %T")}, open(bp, "w"))
            handled_blocked.add(cnnae_tag)
            log(f"CNN-AE {cnnae_tag} full依赖失败→手动blocked单列(防永久continue)")
    # ② 残锁零退出无产物→FAILED防循环（lock存在+无per_seed/FAILED+无该tag runner进程）
    for d in [R3, f"{BASE}/T21_noncross_round4_N1", f"{BASE}/T19_unit_holdout"]:
        if not os.path.isdir(d):
            continue
        for entry in os.listdir(d):
            if entry.startswith(".lock_"):
                tag = entry[6:]
                fp = f"{d}/per_seed/{tag}.FAILED.json"; pp = f"{d}/per_seed/{tag}.json"
                if os.path.exists(fp) or os.path.exists(pp) or tag in handled_residual:
                    continue
                # 无该tag runner进程→残锁零退出无产物
                active = any(tag in l and ("t21_noncross_runner" in l or "t19_runner" in l or "p1a_cnnae" in l) and "grep" not in l
                             for l in ps.split("\n"))
                if not active:
                    json.dump({"tag": tag, "status": "failed", "reason": "residual_lock_no_product",
                               "manual_fallback": True, "note": "不清锁不抢卡记录待自然退出", "time": time.strftime("%F %T")},
                              open(fp, "w"))
                    handled_residual.add(tag)
                    log(f"残锁 {tag} 零退出无产物→手动FAILED防循环(不清锁)")
    time.sleep(120)
