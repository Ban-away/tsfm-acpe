# -*- coding: utf-8 -*-
"""C4 航发气路数据管线（CPU 预处理验证版）—— AeroEngine GasPath Diagnosis benchmark。

职责（本脚本只做数据侧，不做训练）：
  1. 遍历三引擎目录树（EngineA / EngineB / Decay_EngineB），解析文件名提取条件标签；
  2. 逐文件加载 txt（无表头、逗号分隔、50Hz），丢弃末行垃圾行（全 0），校验形状；
  3. 产出 schema JSON（逐引擎/相位/噪声档文件数、形状统计、逐列均值/方差样例）；
  4. 抽样落盘 npz（每引擎×相位 1 个样本文件），供后续 W=600 构窗与训练脚本消费。

已知事实（冻结）：无表头、逗号分隔、50 Hz、29 列；末行是单列垃圾行 `0`（会令 loadtxt 列数崩，必须过滤）；
  行数因引擎/轨迹而异（EngineA 实测 110,035；Decay_EngineB Fine-tuning2 实测 119,725），不做全局形状断言；
  温度写在文件名（−15/0/15/30），测试文件用不可见温度（RandTemp1/2）；
  EngineB 无 Fine-tuning2（有 Fine-tuning1）；Decay_EngineB 有 Fine-tuning2；
  README 只列 27 项，实际 29 列（禁按 README 硬索引）。

用法:
  python c4_gaspath_prep.py --out <json> [--limit N] [--save_npz_dir DIR] [--smoke]
"""
import os, sys, io, json, argparse
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=str,
                default="/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines")
ap.add_argument("--out", type=str, default="/root/autodl-tmp/logs_results/c4_gaspath_schema.json")
ap.add_argument("--save_npz_dir", type=str, default="/root/autodl-tmp/data/gaspath_prep")
ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个文件（0=全部）")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.out = args.out.replace(".json", "_smoke.json")
    if args.limit == 0: args.limit = 8

ROOT = args.root
N_COLS = 29
log(f"=== C4 数据管线 (root=.../{os.path.basename(os.path.dirname(ROOT))}, limit={args.limit or 'all'}, smoke={args.smoke}) ===")

def parse_relpath(rel):
    """从相对路径提取 (engine, phase, noise, fname)。"""
    parts = rel.split(os.sep)
    engine = parts[0]
    phase = parts[1].replace("FlightTrajectoryFor", "").lower() if len(parts) > 1 else ""
    noise = None
    for p in parts:
        if p.startswith("Noise"):
            noise = int(p[5:])
    return engine, phase, noise, parts[-1]

def parse_fname(fname):
    """文件名 → (role, fault, temp_label)。例:
    TrainNonFault-15.txt → (train, NonFault, '-15')
    TestFanFaultRandTemp1.txt → (test, Fan, 'Rand1')
    FineTuneHPCFault... 按前缀归 role=finetune"""
    stem = os.path.splitext(fname)[0]
    if stem.startswith("Train"):
        role, rest = "train", stem[5:]
    elif stem.startswith("Test"):
        role, rest = "test", stem[4:]
    elif stem.lower().startswith("finetune"):
        role, rest = "finetune", stem[8:]
    else:
        role, rest = "unknown", stem
    fault = "NonFault" if "NonFault" in rest else (rest.replace("Fault", "").split("RandTemp")[0] or "unknown")
    temp = "NonFaultT" if "NonFault" in rest else (("Rand" + rest.split("RandTemp")[-1]) if "RandTemp" in rest else rest.replace("Fault", ""))
    return role, fault, temp

def load_file(fp):
    """手动过滤：只保留 29 字段行（末行垃圾行 `0` 是单列，会让 loadtxt 列数崩）。"""
    with open(fp, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    keep = [l for l in lines if l.count(",") == N_COLS - 1]
    dropped = len(lines) - len(keep)
    arr = np.loadtxt(io.StringIO("".join(keep)), delimiter=",") if keep else np.empty((0, 0))
    return arr, dropped > 0

files = []
for r, ds, fs in os.walk(ROOT):
    for x in fs:
        if x.endswith(".txt"):
            files.append(os.path.relpath(os.path.join(r, x), ROOT))
files.sort()
log(f"发现 txt 文件 {len(files)} 个")
if args.limit: files = files[:args.limit]

schema = {"root": ROOT, "n_files_seen": len(files), "n_files_total_tree": None,
          "per_combo": {}, "shape_stats": {}, "column_stats_sample": {}, "npz_samples": [],
          "anomalies": [], "n_cols_frozen": N_COLS}
os.makedirs(args.save_npz_dir, exist_ok=True)

shape_counter, npz_saved, saved_keys = {}, 0, set()
for i, rel in enumerate(files):
    fp = os.path.join(ROOT, rel)
    engine, phase, noise, fname = parse_relpath(rel)
    role, fault, temp = parse_fname(fname)
    try:
        arr, dropped = load_file(fp)
    except Exception as e:
        schema["anomalies"].append({"file": rel, "error": str(e)}); continue
    combo = f"{engine}/{phase}/noise{noise}"
    c = schema["per_combo"].setdefault(combo, {"n": 0, "roles": {}, "faults": {}, "temps": {}, "shapes": {}})
    c["n"] += 1
    c["roles"][role] = c["roles"].get(role, 0) + 1
    c["faults"][fault] = c["faults"].get(fault, 0) + 1
    c["temps"][temp] = c["temps"].get(temp, 0) + 1
    sh = f"{arr.shape[0]}x{arr.shape[1]}" if arr.ndim == 2 else f"ndim{arr.ndim}"
    c["shapes"][sh] = c["shapes"].get(sh, 0) + 1
    shape_counter[sh] = shape_counter.get(sh, 0) + 1
    if dropped:
        c["dropped_last_row"] = c.get("dropped_last_row", 0) + 1
    # 每引擎×相位存 1 个 npz 样本（垃圾行已过滤）
    key = f"{engine}/{phase}"
    if key not in saved_keys and arr.ndim == 2:
        out_npz = os.path.join(args.save_npz_dir, f"{engine}_{phase}_sample.npz")
        np.savez_compressed(out_npz, X=arr.astype(np.float32),
                            meta=json.dumps({"engine": engine, "phase": phase, "noise": noise,
                                             "role": role, "fault": fault, "temp": temp,
                                             "file": rel, "dropped_last_row": dropped}))
        schema["npz_samples"].append(f"{engine}__{phase}")
        saved_keys.add(key)
        npz_saved += 1
    # 每引擎×相位记一次逐列统计
    if arr.ndim == 2 and f"{engine}/{phase}" not in schema["column_stats_sample"]:
        schema["column_stats_sample"][f"{engine}/{phase}"] = {
            "file": rel, "n_cols": int(arr.shape[1]),
            "col_mean": [round(float(v), 4) for v in arr.mean(0)],
            "col_std": [round(float(v), 4) for v in arr.std(0)]}
    if (i + 1) % 20 == 0: log(f"  ... {i+1}/{len(files)}")

# 树内全部 txt 总数
total = 0
for r, ds, fs in os.walk(ROOT):
    total += sum(1 for x in fs if x.endswith(".txt"))
schema["n_files_total_tree"] = total

log(f"\n形状分布: {shape_counter}")
log(f"npz 样本 {npz_saved} 个 → {args.save_npz_dir}")
log(f"异常记录 {len(schema['anomalies'])} 条")
for a in schema["anomalies"][:6]: log(f"  {a}")

with open(args.out, "w") as f:
    json.dump(schema, f, indent=2, ensure_ascii=False)
log(f"schema: {args.out}")

# ===== 自检断言（结构层面，全量跑时生效）=====
assert total == 202, f"树内 txt 总数 {total} != 预期 202（另含 1 个 README.txt 不计）"
combos = schema["per_combo"]
def combo_n(engine, phase):
    return sum(v.get("n", 0) for k, v in combos.items() if k.startswith(f"{engine}/{phase}"))
assert combo_n("EngineA", "training") == 60, f"EngineA training {combo_n('EngineA','training')} != 60"
assert combo_n("EngineB", "fine-tuning1") == 16, f"EngineB fine-tuning1 {combo_n('EngineB','fine-tuning1')} != 16"
assert combo_n("EngineA", "testing") == 30, f"EngineA testing {combo_n('EngineA','testing')} != 30"
assert combo_n("EngineB", "testing") == 40, f"EngineB testing {combo_n('EngineB','testing')} != 40"
assert combo_n("Decay_EngineB", "fine-tuning2") == 16
assert combo_n("Decay_EngineB", "testing") == 40
# 组合内形状一致性
for k, v in combos.items():
    assert len(v.get("shapes", {})) <= 1, f"{k} 组合内形状不一致: {v['shapes']}"
log("\n自检通过：202 文件、三引擎分档结构、组合内形状一致。")
log("Done.")
