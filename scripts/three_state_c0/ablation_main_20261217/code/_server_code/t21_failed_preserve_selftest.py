# -*- coding: utf-8 -*-
"""Codex16:26失败记录保留自测（临时目录模拟两情形,不触live）：
有p0_ncm详细FAILED(含loss_curve)→保留不覆盖+outer另存;无FAILED→写简版(仍不覆盖已有)。"""
import os, json, tempfile
def write_failed(OD, tag, rc, detailed_exists):
    # 复刻t21_noncross_runner修复后rc≠0逻辑
    fp = f"{OD}/per_seed/{tag}.FAILED.json"
    if os.path.exists(fp):
        json.dump({"tag": tag, "outer_exit_code": rc, "note": "保留详细FAILED"}, open(f"{OD}/per_seed/{tag}.outer_exit.json", "w"))
    else:
        json.dump({"tag": tag, "exit_code": rc, "status": "failed"}, open(fp, "w"))
results = []
# 情形1：有详细FAILED（含loss_curve）→保留+outer另存
td = tempfile.mkdtemp(); os.makedirs(f"{td}/per_seed")
tag = "nc_DS04_full_s456"
detailed = {"tag": tag, "converged": False, "status": "diverged", "diverged_epoch": 38,
            "final_loss": float("nan"), "loss_curve": [594.3, 213.1, 152.6, 100.0], "kl_curve": [0.1, 0.2]}
json.dump(detailed, open(f"{td}/per_seed/{tag}.FAILED.json", "w"))
before = open(f"{td}/per_seed/{tag}.FAILED.json").read()
write_failed(td, tag, 3, True)
after = open(f"{td}/per_seed/{tag}.FAILED.json").read()
outer_exists = os.path.exists(f"{td}/per_seed/{tag}.outer_exit.json")
outer = json.load(open(f"{td}/per_seed/{tag}.outer_exit.json")) if outer_exists else {}
results.append(("detailed_preserved_not_overwritten", before == after and "loss_curve" in after, f"curve_kept={'loss_curve' in after}"))
results.append(("outer_exit_separate", outer_exists and outer.get("outer_exit_code") == 3, f"outer={outer.get('outer_exit_code')}"))
# 情形2：无FAILED→写简版
td2 = tempfile.mkdtemp(); os.makedirs(f"{td2}/per_seed")
tag2 = "nc_DS07_no_s42"
write_failed(td2, tag2, 1, False)
fp2 = f"{td2}/per_seed/{tag2}.FAILED.json"
simp = json.load(open(fp2)) if os.path.exists(fp2) else {}
results.append(("no_failed_write_simplified", os.path.exists(fp2) and simp.get("status") == "failed" and "loss_curve" not in simp, f"simp={simp.get('status')}"))
# 情形3：简版已存在再写→不覆盖（保留已有）
before2 = open(fp2).read()
write_failed(td2, tag2, 2, False)
after2 = open(fp2).read()
results.append(("existing_simplified_not_overwritten", before2 == after2, "简版保留"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("T21_FAILED_PRESERVE_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
