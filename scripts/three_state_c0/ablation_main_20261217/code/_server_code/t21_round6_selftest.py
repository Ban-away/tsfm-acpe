# -*- coding: utf-8 -*-
"""Codex03:38 round6负例自测+容量算例：缺清单/低容量/在训误判/抢卡防护;8.25GiB下可发几项。"""
import os, json, tempfile
PER = 0.46; SAFETY = 1.0
def tag_running(tag, ps_lines):
    if tag.startswith("t19_"):
        p = tag.split("_"); v, a = p[1], p[2]
        return any("t19_runner.py" in l and f"--variant {v}" in l and f"--arm {a}" in l for l in ps_lines)
    return any("p0_ncm.py" in l and f"--tag {tag}" in l for l in ps_lines)
results = []
# 在训误判排除：DS01在训→非launchable
ps_ds01 = ["python p0_ncm.py --tag nc_DS01_full_s123 --gpu 0"]
results.append(("DS01_running_excluded", tag_running("nc_DS01_full_s123", ps_ds01), "DS01在训tag_running=True排除非launchable"))
ps_t19 = ["python t19_runner.py --variant ALL --arm full --gpu 2"]
results.append(("T19_running_excluded", tag_running("t19_ALL_full_s42", ps_t19), "T19在训t19_runner检测排除"))
results.append(("idle_tag_not_running", not tag_running("nc_DS03_full_s123", ps_ds01), "未启动tag非running=真launchable"))
# 动态容量算例（非remaining×0.46虚高）
def need(inflight):
    return (inflight + 1) * PER + SAFETY
results.append(("capacity_inflight0", abs(need(0) - 1.46) < 0.01, f"在途0+新1需{need(0):.2f}GiB"))
results.append(("capacity_inflight4", abs(need(4) - 3.30) < 0.01, f"在途4+新1需{need(4):.2f}GiB(5×0.46+1)"))
free = 8.25
max_items = int((free - SAFETY) / PER)
results.append(("capacity_8.25GiB_items", max_items == 15, f"8.25GiB下可发{max_items}项((8.25-1)/0.46),GPU限4并发"))
results.append(("not_remaining_x046_inflated", 32 * PER + SAFETY > free, f"旧remaining32×0.46+1={32*PER+SAFETY:.2f}GiB>8.25虚高,动态在途修正"))
# 低容量等待
results.append(("low_capacity_wait", free < need(20), "在途20需10.66>8.25→等待归档释放"))
# 缺清单→busy
def manifest_valid(d, cnt):
    mp = f"{d}/first42_expected.json"
    if not os.path.exists(mp):
        return False
    tags = json.load(open(mp)).get("tags", [])
    return bool(tags) and len(tags) == cnt and len(set(tags)) == len(tags)
td = tempfile.mkdtemp()
results.append(("missing_manifest_busy", not manifest_valid(td, 32), "缺清单→禁启动待核"))
os.makedirs(td, exist_ok=True); json.dump({"tags": []}, open(f"{td}/first42_expected.json", "w"))
results.append(("empty_manifest_busy", not manifest_valid(td, 32), "空清单→禁启动"))
# 抢卡防护（free_gpu exclude占用卡）
def free_gpu_sim(mem, occupied, exclude):
    for g in ["0", "1", "2", "3"]:
        if g in exclude or mem.get(g, 99999) >= 500 or g in occupied:
            continue
        return g
    return None
results.append(("grab_card_prevented", free_gpu_sim({"0": 4, "1": 15000, "2": 15000, "3": 15000}, set(), {"0"}) is None, "gpu_busy占用卡排除禁抢卡"))
results.append(("handoff_occupied_not_free", free_gpu_sim({"0": 4}, {"0"}, set()) is None, "交卡间隙被占不算闲"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("ROUND6_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
