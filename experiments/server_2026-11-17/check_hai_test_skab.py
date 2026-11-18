# -*- coding: utf-8 -*-
"""检查HAI test文件攻击标签 + SKAB完整结构。"""
import pandas as pd, numpy as np, glob, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

print("=" * 60)
print("HAI 22.04 test文件攻击标签")
print("=" * 60)
test_csvs = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/hai-22.04/test*.csv"))
print(f"test文件: {len(test_csvs)}")
for f in test_csvs:
    df = pd.read_csv(f, on_bad_lines="skip")
    fname = os.path.basename(f)
    label_cols = [c for c in df.columns if "attack" in c.lower() or "label" in c.lower()]
    print(f"\n  {fname}: {len(df)}行, {len(df.columns)}列")
    for lc in label_cols:
        vals = df[lc].value_counts().to_dict()
        p = df[lc].sum() / len(df) if df[lc].dtype in ["int64", "float64", "bool"] else 0
        print(f"    {lc}: 异常率={p:.2%}, 分布={vals}")

# 合并所有test文件的攻击段
all_test = [pd.read_csv(f, on_bad_lines="skip") for f in test_csvs]
df_all = pd.concat(all_test, ignore_index=True)
if "Attack" in df_all.columns:
    total_p = df_all["Attack"].sum() / len(df_all)
    trivial_f1 = 2 * total_p / (1 + total_p)
    print(f"\n  全部test合并: {len(df_all)}行, Attack异常率={total_p:.2%}, 全正F1={trivial_f1:.3f}")
    # 攻击段长度分布
    attack_runs = []
    in_attack = False
    start = 0
    for i, v in enumerate(df_all["Attack"]):
        if v > 0 and not in_attack:
            in_attack = True
            start = i
        elif v == 0 and in_attack:
            in_attack = False
            attack_runs.append(i - start)
    if in_attack:
        attack_runs.append(len(df_all) - start)
    print(f"  攻击段数: {len(attack_runs)}, 长度分布: min={min(attack_runs)}, max={max(attack_runs)}, mean={np.mean(attack_runs):.0f}")

print("\n" + "=" * 60)
print("SKAB 完整结构")
print("=" * 60)
# 列出所有目录
for root, dirs, files in os.walk("/root/autodl-tmp/data/SKAB"):
    level = root.replace("/root/autodl-tmp/data/SKAB", "").count(os.sep)
    if level <= 2:
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        if level <= 1:
            for f in sorted(files)[:5]:
                print(f"{indent}  {f}")
            if len(files) > 5:
                print(f"{indent}  ... ({len(files)} files)")

# 检查SKAB的valve目录（通常有标签）
valve_dir = "/root/autodl-tmp/data/SKAB/data/valve"
if os.path.exists(valve_dir):
    print(f"\n--- valve目录 ---")
    for f in sorted(os.listdir(valve_dir))[:3]:
        fp = os.path.join(valve_dir, f)
        df_s = pd.read_csv(fp, index_col=0)
        print(f"  {f}: {df_s.shape}, 列={list(df_s.columns[-5:])}")
        # 检查最后一列是否是标签
        last_col = df_s.columns[-1]
        if df_s[last_col].dtype in ["int64", "bool", "float64"]:
            p = df_s[last_col].sum() / len(df_s)
            print(f"    {last_col}: 异常率={p:.2%}")

# 检查other目录
other_dir = "/root/autodl-tmp/data/SKAB/data/other"
if os.path.exists(other_dir):
    print(f"\n--- other目录 ---")
    f1 = sorted(os.listdir(other_dir))[0]
    df_s = pd.read_csv(os.path.join(other_dir, f1), index_col=0)
    print(f"  {f1}: {df_s.shape}")
    print(f"  列: {list(df_s.columns)}")
