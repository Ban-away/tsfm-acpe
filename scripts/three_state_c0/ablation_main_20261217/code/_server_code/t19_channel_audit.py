# -*- coding: utf-8 -*-
"""Codex01:43③T19通道产物核查（CPU只读,勿重训/改协议）：
npz验证/测试通道误差缺失核查+_test_keys.npz归档完整性(远端10本地0)+逐件哈希+可复现恢复方案。"""
import os, json, glob, hashlib
import numpy as np
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
T19 = f"{BASE}/T19_unit_holdout"
LOCAL = "方案与实验/实验结果/主配置消融_20261217/T19_unit_holdout"   # 本地镜像（相对工作目录,服务器侧无）
report = {"npz_keys": {}, "test_keys_count": {}, "channel_missing": [], "recovery_plan": {}}
# T19 npz键核查（验证/测试通道误差）
for f in sorted(glob.glob(f"{T19}/raw_scores/*.npz")):
    bn = os.path.basename(f)
    z = np.load(f)
    keys = list(z.files)
    report["npz_keys"][bn] = keys
    has_channel = any("channel" in k or "scores_ch" in k or "sq" in k for k in keys)
    if not has_channel:
        report["channel_missing"].append(bn)
# _test_keys.npz计数（checkpoints）
tk = glob.glob(f"{T19}/checkpoints/*_test_keys.npz")
report["test_keys_count"]["server"] = len(tk)
report["test_keys_files"] = [os.path.basename(x) for x in tk]
# 逐件哈希（_test_keys + partition_keys）
hashes = {}
for f in sorted(glob.glob(f"{T19}/checkpoints/*_keys.npz")):
    hashes[os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
report["key_file_hashes"] = hashes
# t19_runner score函数核查（scores_max only）
src = open("/root/autodl-tmp/code/scripts/three_state_c0/t19_runner.py", encoding="utf-8").read()
report["score_func_scores_max_only"] = "scores_max" in src and "channel_residual" not in src
report["npz_save_keys"] = [l.strip() for l in src.split("\n") if "np.savez" in l and "raw_scores" in l]
# 恢复方案（不重训,从已存权重同窗复现）
report["recovery_plan"] = {
    "issue": "t19_runner score()仅scores_max,npz缺验证/测试逐通道误差,无法独立标定前三均值/全通道均值",
    "archive_check": "远端checkpoints _test_keys.npz计数vs本地镜像,逐件哈希校验完整性,补齐键及分区索引",
    "recovery": "从已存encoder.pt+head.pt权重+同窗(test_keys/partition_keys)重新前向(不重训),复现原scores_max验证一致后,补存逐通道sq.mean(axis=2) channel_residual+val_channel",
    "acceptance": "同窗复现原分数(scores_max逐位一致)+各规则独立验P99(前三均值/全通道均值),不能复现标明",
    "future_save": "t19_runner后续保存补channel_residual(验证/测试逐通道),保护权重/预处理/随机状态/日志",
    "forbid": "勿擅自重训/新增GPU实验/改协议,可回退修复后反馈,不干扰现有正式训练排队"}
print("=== T19 npz键 ===")
for bn, keys in report["npz_keys"].items():
    print(f"  {bn}: {keys}")
print("=== 通道误差缺失 ===", report["channel_missing"])
print("=== _test_keys计数 ===", report["test_keys_count"])
print("=== score_func_scores_max_only ===", report["score_func_scores_max_only"])
json.dump(report, open(f"{T19}/summary/t19_channel_audit.json", "w"), ensure_ascii=False, indent=1)
print("T19_CHANNEL_AUDIT_DONE")
