# -*- coding: utf-8 -*-
"""严格航班隔离首轮验收（固定预期清单9项,非仅遍历已生成tags）。
缺失/失败/数不符/错版本/串门→非零。全9项真NPZ通过才写AWAITING。"""
import os, sys, json, hashlib, time
import numpy as np
OD = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
# 固定预期9项（各一次seed42）+核定样本数(train,val,test)
EXPECTED = {
    "nc_DS04_full_s42": (2089, 520, 59697), "nc_DS04_no_s42": (2089, 520, 59697),
    "nc_DS07_full_s42": (1594, 398, 47484), "nc_DS07_no_s42": (1594, 398, 47484),
    "nc_DS02_full_s42": (1710, 427, 33428), "nc_DS02_no_s42": (1710, 427, 33428),
    "nc_DS02_cnnae_s42": (1710, 427, 33428),
    "t19_HPTLPT_full_s42": None, "t19_HPTLPT_no_s42": None,   # T19 test数由NPZ权威+KEY_CHECK
}
errors = []
passed = []
for tag, exp_counts in EXPECTED.items():
    cfgp = f"{OD}/configs/{tag}.json"; psp = f"{OD}/per_seed/{tag}.json"
    failp = f"{OD}/per_seed/{tag}.FAILED.json"
    if os.path.exists(failp):
        errors.append(f"{tag}: FAILED（失败保留,验收不通过）"); continue
    if not os.path.exists(psp):
        errors.append(f"{tag}: per_seed缺失（未产出）"); continue
    if not os.path.exists(cfgp):
        errors.append(f"{tag}: config缺失"); continue
    ps = json.load(open(psp)); cfg = json.load(open(cfgp))
    if not ps.get("converged"):
        errors.append(f"{tag}: 非converged"); continue
    # 真NPZ核验
    npzp = ps.get("raw_score_path")
    if not npzp or not os.path.exists(npzp):
        errors.append(f"{tag}: npz缺失"); continue
    try:
        z = np.load(npzp); s = z["scores"]
        if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
            errors.append(f"{tag}: scores空/非有限"); continue
        n = int(s.size)
        for k in ["units", "wt", "y", "yl"]:
            if k not in z.files or len(z[k]) != n:
                errors.append(f"{tag}: npz {k}缺失/长度不符")
        if "val_scores" not in z.files or len(z["val_scores"]) == 0:
            errors.append(f"{tag}: val_scores缺失/空")
        # 窗索引分区校验：NPZ机组⊆config test_units（防串门）
        tu = set(int(x) for x in np.unique(z["units"]))
        cfg_test = set(int(x) for x in (cfg.get("test_units") or []))
        if cfg_test and not tu <= cfg_test:
            errors.append(f"{tag}: NPZ机组{tu - cfg_test}越出test分区(串门)")
    except Exception as e:
        errors.append(f"{tag}: NPZ异常{e}"); continue
    # 样本数核实（DS04/07/DS02对核定值）
    if exp_counts is not None:
        got = (cfg.get("train_windows"), cfg.get("val_windows"), n)
        if got != exp_counts:
            errors.append(f"{tag}: 样本数不符 got={got} expected={exp_counts}")
    # T19 KEY_CHECK no_cross_partition_move
    if tag.startswith("t19_"):
        kc = (cfg.get("downsample_protocol") or {}).get("key_check") or {}
        if not kc.get("no_cross_partition_move"):
            errors.append(f"{tag}: KEY_CHECK no_cross_partition_move非True")
    # 版本记录核验
    if not cfg.get("commit"):
        errors.append(f"{tag}: config无commit版本")
    # 整机留出三分区哈希复算比对（Codex16:12,验证名单可辨别）
    if cfg.get("unit_holdout"):
        m_items = json.load(open(f"{OD}/first42_expected.json")).get("items", {})
        it = m_items.get(tag, {})
        recomputed = hashlib.sha256(json.dumps([cfg.get("train_units"), cfg.get("val_units"), cfg.get("test_units")]).encode()).hexdigest()
        if it.get("part_hash_3way") and it["part_hash_3way"] != recomputed:
            errors.append(f"{tag}: part_hash_3way错配(验证名单不符)")
        if not cfg.get("val_units") or (set(cfg.get("train_units", [])) & set(cfg.get("val_units", []))):
            errors.append(f"{tag}: 整机留出train/val名单交集或缺val")
    passed.append(tag)
if errors:
    print("VERIFY_NONCROSS_FAIL:")
    for e in errors:
        print("  -", e)
    print(f"passed={len(passed)}/9 failed={len(errors)}")
    sys.exit(1)
with open(f"{OD}/AWAITING_CODEX_RELEASE", "w") as f:
    f.write(f"AWAITING_CODEX_RELEASE {time.strftime('%F %T')} — verify_noncross固定9项真NPZ全验通过；"
            "停止；禁自动其余种子/超时放行；须Codex独立核查+按任务/版本/划分/子集/模型限定范围明确放行+captain reassign才批量\n")
print(f"VERIFY_NONCROSS_PASS 9/9项全过 → AWAITING_CODEX_RELEASE written")
