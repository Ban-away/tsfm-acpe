# -*- coding: utf-8 -*-
"""verify_first42 外层验收（Codex修复·真NPZ核验）：
tags非空(否则EMPTY_MANIFEST)+唯一(重复拒)；逐项真实NPZ np.load验scores有限非空、
units/wt/y/yl/val_scores长度一致、窗数==实际测试窗(NPZ权威,manifest/per_seed test_windows若有须一致)、
config_hash/partition_hash真实分区哈希、converged、拒FAILED冲突；全过才写AWAITING；任一失败非零退出。"""
import os, sys, json, hashlib, time
import numpy as np
OD = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1"
mp = f"{OD}/first42_expected.json"
if not os.path.exists(mp):
    print("EMPTY_MANIFEST: first42_expected.json不存在"); sys.exit(1)
m = json.load(open(mp))
tags = m.get("tags") or []
if not tags:
    print("EMPTY_MANIFEST: tags列表为空"); sys.exit(1)
if len(set(tags)) != len(tags):
    print("VERIFY_FIRST42_FAIL: tags重复（须唯一）"); sys.exit(1)
items = m.get("items", {})
errors = []
for tag in tags:
    it = items.get(tag) or {}
    cfgp = f"{OD}/configs/{tag}.json"; psp = f"{OD}/per_seed/{tag}.json"
    failp = f"{OD}/per_seed/{tag}.FAILED.json"
    if os.path.exists(failp):
        errors.append(f"{tag}: FAILED冲突（发散终态不得入验收）"); continue
    if not os.path.exists(cfgp):
        errors.append(f"{tag}: config缺失"); continue
    if not os.path.exists(psp):
        errors.append(f"{tag}: per_seed缺失"); continue
    ps = json.load(open(psp))
    if not ps.get("converged"):
        errors.append(f"{tag}: per_seed非converged"); continue
    cfg = json.load(open(cfgp))
    real_cfg_hash = hashlib.sha256(open(cfgp, "rb").read()).hexdigest()
    if it.get("config_hash") and it["config_hash"] != real_cfg_hash:
        errors.append(f"{tag}: config_hash错配")
    # 版本实际校验（manifest version vs config commit）
    if it.get("version") and cfg.get("commit") and it["version"] != cfg.get("commit"):
        errors.append(f"{tag}: version错配(清单{it['version'][:8]}!=config{cfg.get('commit')[:8]})")
    real_part = hashlib.sha256(json.dumps([cfg.get("train_units"), cfg.get("test_units")]).encode()).hexdigest()
    if it.get("partition_hash") and it["partition_hash"] != real_part:
        errors.append(f"{tag}: partition_hash错配")
    if it.get("train_units") and it["train_units"] != cfg.get("train_units"):
        errors.append(f"{tag}: train_units错配")
    if it.get("test_units") and it["test_units"] != cfg.get("test_units"):
        errors.append(f"{tag}: test_units错配")
    # 真实NPZ核验
    npzp = ps.get("raw_score_path")
    if not npzp or not os.path.exists(npzp):
        errors.append(f"{tag}: npz缺失"); continue
    try:
        z = np.load(npzp)
        s = z["scores"]
        if s.ndim != 1 or s.size == 0:
            errors.append(f"{tag}: scores空或非1维"); continue
        if not np.isfinite(s).all():
            errors.append(f"{tag}: scores含非有限值"); continue
        n = int(s.size)
        for k in ["units", "wt", "y", "yl"]:
            if k not in z.files:
                errors.append(f"{tag}: npz缺{k}"); continue
            if len(z[k]) != n:
                errors.append(f"{tag}: npz {k}长度{len(z[k])}!=scores{n}")
        if "val_scores" not in z.files or len(z["val_scores"]) == 0:
            errors.append(f"{tag}: val_scores缺失或空")
        # 窗索引分区实际校验：NPZ机组须⊆官方test分区
        tu = set(int(x) for x in np.unique(z["units"]))
        cfg_test = set(int(x) for x in (cfg.get("test_units") or []))
        if cfg_test and not tu <= cfg_test:
            errors.append(f"{tag}: NPZ机组{tu - cfg_test}越出官方test分区")
        if not np.isin(z["y"], [0, 1]).all():
            errors.append(f"{tag}: y标签非0/1")
        # 窗数权威=NPZ scores长度；manifest/per_seed若有须一致
        if it.get("n_windows") is not None and it["n_windows"] != n:
            errors.append(f"{tag}: 清单n_windows{it['n_windows']}!=实际NPZ{n}")
        if ps.get("test_windows") is not None and ps["test_windows"] != n:
            errors.append(f"{tag}: per_seed test_windows{ps['test_windows']}!=实际NPZ{n}")
    except Exception as e:
        errors.append(f"{tag}: NPZ读取/核验异常 {e}")
if errors:
    print("VERIFY_FIRST42_FAIL:")
    for e in errors:
        print("  -", e)
    sys.exit(1)
with open(f"{OD}/AWAITING_CODEX_RELEASE", "w") as f:
    f.write(f"AWAITING_CODEX_RELEASE {time.strftime('%F %T')} — verify_first42真NPZ全验通过({len(tags)}项: "
            f"{','.join(tags)})；停止；禁止自动其余种子/超时放行；须Codex独立核查+按任务/版本/划分/子集/模型限定范围明确放行+captain reassign才批量\n")
print(f"VERIFY_FIRST42_PASS {len(tags)}项真NPZ全过 → AWAITING_CODEX_RELEASE written")
