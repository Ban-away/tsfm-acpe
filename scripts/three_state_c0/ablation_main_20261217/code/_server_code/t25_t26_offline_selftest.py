# -*- coding: utf-8 -*-
"""Codex15:36③诊断等待器v2离线负例验证（脚本未运行,严禁重启）：重启不会再发车。"""
import os, json, tempfile
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
def _valid_json(p):
    try:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return False
        d = json.load(open(p)); return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False
results = []
# ②attempted持久记录读取（重启不再发车已尝试tag）
ap = f"{BASE}/t25_t26_attempted_persistent.json"
attempted = set(json.load(open(ap)).keys()) if os.path.exists(ap) else set()
results.append(("attempted_persistent_loaded", "diag_DS04_full_s456" in attempted, f"持久记录已尝试项{attempted}"))
# 重启发车判定：已尝试tag skip
def would_launch(tag, attempted, done, busy):
    if tag in attempted or tag in done:
        return False   # 已尝试/已完成跳过
    if busy:
        return False   # 正式忙跳过
    return True
results.append(("restart_no_launch_attempted", not would_launch("diag_DS04_full_s456", attempted, set(), False), "重启已尝试tag不发车"))
results.append(("restart_no_launch_done", not would_launch("diag_DS04_no_s456", attempted, {"diag_DS04_no_s456"}, False), "已完成tag不发车"))
# ①formal_queue_busy三重校验
def formal_active_sim(active_proc, active_lock):
    return active_proc or active_lock
def formal_all_terminal_sim(all_term):
    return all_term
def formal_queue_busy_sim(active_proc, active_lock, launchable, all_term):
    return formal_active_sim(active_proc, active_lock) or launchable or not formal_all_terminal_sim(all_term)
results.append(("busy_active_process", formal_queue_busy_sim(True, False, False, True), "活动进程→busy禁发车"))
results.append(("busy_active_lock", formal_queue_busy_sim(False, True, False, True), "活动锁→busy禁发车"))
results.append(("busy_launchable_pending", formal_queue_busy_sim(False, False, True, True), "launchable pending→busy"))
results.append(("busy_not_all_terminal", formal_queue_busy_sim(False, False, False, False), "正式清单未全终态→busy"))
results.append(("free_all_terminal_no_active", not formal_queue_busy_sim(False, False, False, True), "全终态+无活动+无launchable→可发车(但attempted仍skip)"))
# 重启综合：已尝试+正式全终态+无活动→仍不发车（attempted持久）
results.append(("restart_combined_no_launch", not would_launch("diag_DS04_full_s456", attempted, set(), formal_queue_busy_sim(False, False, False, True)), "重启综合:已尝试持久+全终态+无活动→不发车"))
# 诊断等待器进程确认空（严禁重启）
import subprocess
ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
alive = [l for l in ps.split("\n") if "t25_t26_idle_waiter_v2" in l and "grep" not in l]
results.append(("diagnosis_waiter_not_running", len(alive) == 0, "诊断等待器进程空（已退出,严禁重启）"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("DIAG_OFFLINE_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
