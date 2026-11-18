# -*- coding: utf-8 -*-
import sys, io, json, os, glob
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

# 1. E4结果
log("=== E4结果 ===")
files = glob.glob("/root/autodl-tmp/logs_results/E4_*/e4_baseline_reset_results.json")
if files:
    with open(files[0]) as f: r = json.load(f)
    log(json.dumps(r, indent=2)[:600])
else:
    log("not found")

# 2. E6脚本
log("\n=== E6脚本 ===")
e6_py = glob.glob("/root/autodl-tmp/code/experiments/supplement/E6_*/e6_tsb_ad.py")
e6_bak = glob.glob("/root/autodl-tmp/code/experiments/supplement/E6_*/e6_tsb_ad.py.bak")
log(f"  .py: {e6_py}")
log(f"  .bak: {e6_bak}")
if e6_bak and not e6_py:
    os.rename(e6_bak[0], e6_bak[0].replace(".bak", ""))
    log("  Restored!")

# 3. metrics_complete
log("\n=== metrics_complete ===")
try:
    with open("/root/autodl-tmp/logs_results/metrics_complete.json") as f: r = json.load(f)
    if "ecross" in r:
        for ds, data in r["ecross"].items():
            log(f"  {ds}: F1={data.get('F1',0):.4f}, Effective={data.get('Effective',False)}")
except Exception as e:
    log(f"  error: {e}")

# 4. E9归一化
log("\n=== E9 ===")
try:
    with open("/root/autodl-tmp/logs_results/e9_normalization_results.json") as f: r = json.load(f)
    log(json.dumps(r, indent=2)[:300])
except Exception as e:
    log(f"  error: {e}")

# 5. T-S5
log("\n=== T-S5 ===")
try:
    with open("/root/autodl-tmp/logs_results/ts5_protocol_review.json") as f: r = json.load(f)
    log(json.dumps(r, indent=2)[:300])
except Exception as e:
    log(f"  error: {e}")

# 6. E3 A s456进度
log("\n=== E3 A s456 ===")
os.system("tail -3 /root/autodl-tmp/logs_results/e3_A_none_seed456_supplement.log 2>/dev/null")

# 7. Chronos消融
log("\n=== Chronos消融 ===")
for name, logname in [("full", "ablation_full_fulldata"), ("restoreIN", "ablation_restoreIN_fulldata"), ("random_init", "ablation_random_init_fulldata")]:
    os.system(f"grep 'Ep ' /root/autodl-tmp/logs_results/{logname}.log 2>/dev/null | tail -1")

log("\nDONE")
