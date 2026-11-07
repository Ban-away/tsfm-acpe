# -*- coding: utf-8 -*-
"""修复检测延迟：t_s_cycle 存的是机组内行号，不需要再减 first_row。"""
import numpy as np, json, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
RESULTS_DIR = "/root/autodl-tmp/code/runs/full_validation"

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

TEST_UNITS = [11, 14, 15, 20]

with open(os.path.join(RESULTS_DIR, "K_detection_delay.json")) as f:
    delay_data = json.load(f)

per_unit = delay_data["results"]["per_unit"]
fixed_delays = {}

print("=== 检测延迟修复（机组内行号→飞行周期）===")
print(f"{'机组':<6} {'t_s行号':<10} {'告警行号':<10} {'t_s周期':<10} {'告警周期':<10} {'延迟周期':<10} {'总周期':<8} {'状态'}")
print("-" * 80)

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    cyc = ud["cyc"]
    n_rows = len(cyc)
    
    r = per_unit[str(u)]
    t_s_local = r["t_s_cycle"]  # 机组内行号（已减 first_row）
    alarm_local = r["delays"]["P99"]["alarm_cycle"]  # 机组内行号
    
    # 直接用机组内行号查 cyc
    t_s_cyc = int(cyc[t_s_local]) if 0 <= t_s_local < n_rows else -1
    alarm_cyc = int(cyc[alarm_local]) if 0 <= alarm_local < n_rows else -1
    
    delay_cyc = alarm_cyc - t_s_cyc if alarm_cyc > 0 and t_s_cyc > 0 else None
    total_cyc = int(cyc.max())
    
    if delay_cyc is not None and delay_cyc < 0:
        status = f"提前{-delay_cyc}周期"
    elif delay_cyc is not None and delay_cyc > 0:
        status = f"延迟{delay_cyc}周期"
    elif delay_cyc == 0:
        status = "准实时"
    else:
        status = "未告警"
    
    fixed_delays[u] = {
        "t_s_row_local": t_s_local,
        "alarm_row_local": alarm_local,
        "t_s_cycle": t_s_cyc,
        "alarm_cycle": alarm_cyc,
        "delay_cycles": delay_cyc,
        "early_warning": delay_cyc is not None and delay_cyc < 0,
        "lead_cycles": int(-delay_cyc) if delay_cyc and delay_cyc < 0 else 0,
        "total_cycles": total_cyc,
        "lead_ratio": float(-delay_cyc / t_s_cyc) if delay_cyc and delay_cyc < 0 and t_s_cyc > 0 else None,
    }
    
    print(f"  u{u:<4} {t_s_local:<10} {alarm_local:<10} {t_s_cyc:<10} {alarm_cyc:<10} {str(delay_cyc):<10} {total_cyc:<8} {status}")

# 保存
delay_data["results"]["per_unit_fixed"] = {str(k): v for k, v in fixed_delays.items()}
delay_data["results"]["fix_note"] = "per_unit_fixed: 机组内行号直接查 cyc 数组转换为飞行周期"
with open(os.path.join(RESULTS_DIR, "K_detection_delay.json"), "w") as f:
    json.dump(delay_data, f, indent=2, default=str)

print("\n已保存修复版")
print("DONE")
