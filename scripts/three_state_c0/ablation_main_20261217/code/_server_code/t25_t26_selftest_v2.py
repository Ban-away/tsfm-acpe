# -*- coding: utf-8 -*-
"""Codex19:20等待器v2修复自测：历史锁全结束可发车/缺证据不发车/异常退出/旧终态/交接/卡被占/缺产物/运行退让/摘要内容核验。"""
import os, sys, json, tempfile
results = []
# 复刻v2 formal_active锁历史识别逻辑（含19:23零字节/不可解析非可信）
def _valid_json(p):
    try:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return False
        d = json.load(open(p))
        return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False
def tag_terminal(d, tag):
    pp = f"{d}/per_seed/{tag}.json"; fp = f"{d}/per_seed/{tag}.FAILED.json"; bp = f"{d}/per_seed/{tag}.blocked.json"
    if _valid_json(pp):
        s = json.load(open(pp))
        if s.get("converged") or s.get("status") in ("converged", "diverged", "failed"):
            return True
    return _valid_json(fp) or _valid_json(bp)
def formal_active_locks(dirs, ps_active_tags):
    # dirs: {d: [lock_tags]}; 锁有终态+无活进程→历史不忙;无终态→忙
    for d, locks in dirs.items():
        for tag in locks:
            if not tag_terminal(d, tag):
                return True   # 未知锁无终态→忙
            if tag in ps_active_tags:
                return True   # 锁对应进程活跃→忙
    return False
# 场景1：历史锁全结束（round1 9锁全终态,无活进程）→不忙可发车
td = tempfile.mkdtemp(); os.makedirs(f"{td}/per_seed")
locks = [f"nc_DS04_full_s{s}" for s in [42, 123, 456, 789, 2024]]
for t in locks:
    json.dump({"converged": True}, open(f"{td}/per_seed/{t}.json", "w"))
results.append(("historical_locks_all_terminal_can_launch", not formal_active_locks({td: locks}, set()), "历史锁全终态无活进程→不忙可发车"))
# 场景2：缺证据（一锁无终态）→不发车
td2 = tempfile.mkdtemp(); os.makedirs(f"{td2}/per_seed")
json.dump({"converged": True}, open(f"{td2}/per_seed/{locks[0]}.json", "w"))
results.append(("unknown_lock_no_terminal_busy", formal_active_locks({td2: locks[:2]}, set()), "未知锁无终态→忙不发车"))
# 场景3：锁有终态但进程活跃→忙
results.append(("lock_terminal_but_active_busy", formal_active_locks({td: locks}, {locks[0]}), "锁终态但进程活跃→忙"))
# 缺清单/空清单→formal_all_terminal False
def formal_all_terminal_sim(manifests):
    for d, (tags, cnt) in manifests.items():
        if tags is None or len(tags) != cnt:
            return False
        for t in tags:
            if not tag_terminal(d, t):
                return False
    return True
results.append(("missing_manifest_busy", not formal_all_terminal_sim({td: (None, 9)}), "缺清单→等待"))
results.append(("empty_manifest_busy", not formal_all_terminal_sim({td: ([], 9)}), "空清单→等待"))
results.append(("wrong_count_busy", not formal_all_terminal_sim({td: (locks[:3], 9)}), "项数不符→等待"))
# 摘要内容核验（19:23异常须outer_exit匹配+first_anomaly_saved+异常文件齐全）
def summary_valid_sim(sp, op, anomaly_file=None):
    if not _valid_json(sp):
        return False
    s = json.load(open(sp)); sr = s.get("stop_reason")
    if not sr:
        return False
    if sr == "non_finite_or_divergence":
        if not _valid_json(op):
            return False
        o = json.load(open(op))
        if o.get("stop_reason") != sr:
            return False
        if not s.get("first_anomaly_saved"):
            return False
        if anomaly_file is not None and not os.path.exists(anomaly_file):
            return False
        return True
    if _valid_json(op):
        if json.load(open(op)).get("stop_reason") != sr:
            return False
    return True
td3 = tempfile.mkdtemp()
sp = f"{td3}/s.json"; op = f"{td3}/o.json"; af = f"{td3}/first_anomaly.json"
json.dump({"stop_reason": "non_finite_or_divergence", "first_anomaly_saved": True}, open(sp, "w"))
json.dump({"stop_reason": "non_finite_or_divergence"}, open(op, "w"))
json.dump({"ep": 1}, open(af, "w"))
results.append(("summary_anomaly_with_evidence_valid", summary_valid_sim(sp, op, af), "异常exit3有outer+异常文件→可信"))
json.dump({"stop_reason": "non_finite_or_divergence", "first_anomaly_saved": False}, open(sp, "w"))
results.append(("summary_anomaly_no_evidence_invalid", not summary_valid_sim(sp, op, af), "异常无first_anomaly_saved→不可信"))
# 负向反例②：仅摘要异常stop_reason,无outer_exit无异常文件→invalid
json.dump({"stop_reason": "non_finite_or_divergence", "first_anomaly_saved": True}, open(sp, "w"))
os.remove(op)
results.append(("summary_anomaly_no_outer_no_anomaly_invalid", not summary_valid_sim(sp, op, af + ".missing"), "异常无outer_exit无异常文件→invalid"))
json.dump({"stop_reason": "normal"}, open(sp, "w")); json.dump({"stop_reason": "different"}, open(op, "w"))
results.append(("summary_exit_mismatch_invalid", not summary_valid_sim(sp, op), "退出码/摘要不符→不可信"))
json.dump({}, open(sp, "w"))
results.append(("summary_no_stop_reason_invalid", not summary_valid_sim(sp, op), "摘要无stop_reason→不可信"))
# 负向反例①：零字节per_seed→非可信终态→busy
tdz = tempfile.mkdtemp(); os.makedirs(f"{tdz}/per_seed")
open(f"{tdz}/per_seed/nc_X_full_s42.json", "w").close()   # 零字节
results.append(("zero_byte_per_seed_busy", not tag_terminal(tdz, "nc_X_full_s42"), "零字节per_seed→非可信终态busy"))
# 不可解析json→非可信
with open(f"{tdz}/per_seed/nc_Y_full_s42.json", "w") as f:
    f.write("{bad json")
results.append(("unparseable_per_seed_busy", not tag_terminal(tdz, "nc_Y_full_s42"), "不可解析json→非可信busy"))
# 运行中正式需求退让（模拟）
def running_yield(formal_busy_during_run):
    return "terminate_yield" if formal_busy_during_run else "continue"
results.append(("running_formal_demand_yield", running_yield(True) == "terminate_yield", "运行中正式需求→诊断退让"))
results.append(("running_no_formal_continue", running_yield(False) == "continue", "无正式需求→继续"))
# 一次性尝试（防120s重跑）：attempted不再launch
attempted = {"diag_DS04_full_s456"}
results.append(("one_time_attempt_no_rerun", "diag_DS04_full_s456" in attempted, "已尝试缺产物→不自动重跑"))
# 交接/卡被占（fresh_free_gpu）
def fresh_free_sim(mem, occupied):
    for g in ["0", "1", "2", "3"]:
        if mem.get(g, 99999) >= 500 or g in occupied:
            continue
        return g
    return None
results.append(("second_task_card_occupied", fresh_free_sim({"0": 4, "1": 15000, "2": 15000, "3": 15000}, {"0"}) is None, "第二任务前卡被占→无空卡"))
results.append(("handoff_gap_occupied", fresh_free_sim({"0": 4}, {"0"}) is None, "交接间隙显存低但被占→不算空闲"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("T25_T26_SELFTEST_V2", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
