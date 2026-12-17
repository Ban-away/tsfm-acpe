# -*- coding: utf-8 -*-
"""t1 清理执行：仅在本地归档 md5 全部校验通过(ALL_OK)后运行。
先复核服务器归档 md5，再删除源文件与暂存归档，最后记录 df。"""
import os, hashlib, shutil, subprocess, json

AR = "/root/autodl-tmp/_cleanup_archive_20261217"
EXPECT = {
    "dataset_ncmapss.tar.gz": "62c31307149e6ec1f642659309425b80",
    "tranad_artifacts.tar.gz": "671d9d48f2a07a3cc5921f928d810177",
    "gt_dynamic_logs.tar.gz": "f93411d1a2fe42b671176662bf7b0782",
    "fdi_ds03_relation_logs.tar.gz": "ab4b56d826ebfbe5d5f7b06cf36c12f4",
}

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

print("=== df before ===")
print(subprocess.run(["df", "-h", "/root/autodl-tmp"], capture_output=True, text=True).stdout)

# 1) 复核暂存归档 md5（aero_features.pt 直接从原路径下载，原文件即将删除，先核 md5）
for name, expect in EXPECT.items():
    p = os.path.join(AR, name)
    got = md5(p)
    assert got == expect, f"{name} md5 mismatch: {got}"
    print("archive OK:", name)
aero = "/root/autodl-tmp/results/aero_features.pt"
assert md5(aero) == "edd6fcd3978f2d42f9df06420e53bc30", "aero_features.pt md5 mismatch"
print("archive OK: aero_features.pt (原路径)")
for fn in ["sota_provenance.json", "TranAD_local_changes.patch",
           "Anomaly-Transformer_local_changes.patch", "Time-Series-Library_local_changes.patch",
           "TimesNet_local_changes.patch"]:
    assert os.path.exists(os.path.join(AR, fn)), fn
print("provenance files present")

# 2) 删除目标（全部为硬编码绝对路径，逐一确认存在且在 /root/autodl-tmp 下）
targets = [
    "/root/autodl-tmp/code/sota/dataset_ncmapss",
    "/root/autodl-tmp/code/sota/TranAD/.git",
    "/root/autodl-tmp/code/sota/TranAD/plots",
    "/root/autodl-tmp/code/sota/TranAD/processed",
    "/root/autodl-tmp/code/sota/TranAD/checkpoints",
    "/root/autodl-tmp/results/aero_features.pt",
    "/root/autodl-tmp/logs_results/GT_dynamic",
    "/root/autodl-tmp/logs_results/GT_dynamic_h15",
    "/root/autodl-tmp/logs_results/GT_dynamic_h30",
    "/root/autodl-tmp/logs_results/GT_dynamic_h60",
    "/root/autodl-tmp/logs_results/GT_dynamic_h120",
    "/root/autodl-tmp/logs_results/FDI_DS03_relation",
    "/root/autodl-tmp/logs_results/FDI_DS03_relation_truth_target",
    "/root/autodl-tmp/logs_results/FDI_DS03_relation_truth_hgb",
    "/root/autodl-tmp/logs_results/FDI_DS03_relation_enginecal",
]
for t in targets:
    assert t.startswith("/root/autodl-tmp/") and os.path.exists(t), t
for t in targets:
    if os.path.isdir(t):
        shutil.rmtree(t)
    else:
        os.remove(t)
    print("deleted:", t)

# 3) 删除暂存归档（本地已校验持有）
shutil.rmtree(AR)
print("deleted staging:", AR)

print("=== df after ===")
df = subprocess.run(["df", "-h", "/root/autodl-tmp"], capture_output=True, text=True).stdout
print(df)
avail = subprocess.run(["df", "--output=avail", "-B1", "/root/autodl-tmp"], capture_output=True, text=True).stdout.split()[-1]
avail_gb = int(avail) / 1e9
print(f"AVAIL_GB={avail_gb:.2f}")
assert avail_gb >= 5.0, "空闲不足5GB"
json.dump({"avail_gb": avail_gb, "df": df, "deleted": targets + [AR]},
          open("/root/autodl-tmp/code/runs/ablation_main_20261217/cleanup_evidence.json", "w"), indent=1)
print("CLEANUP_OK")
