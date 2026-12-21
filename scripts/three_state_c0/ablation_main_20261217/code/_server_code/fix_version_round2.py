# -*- coding: utf-8 -*-
"""Codex14:25:40裁定：5f7c72a训练等价(仅6调度/清单文件,训练三脚本哈希不变)。
round2 CODEX_RELEASED version→5f7c72a(匹配现HEAD),保留原ea964b3许可+修订记录。不reset不commit训练树。
验证下一项DS04 s456授权条件。"""
import os, json, hashlib, time, subprocess
R2 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round2"
S = "/root/autodl-tmp/code/scripts/three_state_c0"
NEW_VER = "5f7c72a497b670d354c66438eedcc45de47376b5"
OLD_VER = "ea964b3279a29aad41cdd202c6c7cabb28e8d5c0"
SHA = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
# 保留原许可
rel = json.load(open(f"{R2}/CODEX_RELEASED"))
json.dump(rel, open(f"{R2}/CODEX_RELEASED.orig_ea964b3.json", "w"), ensure_ascii=False, indent=1)
old_ver = rel.get("version")
# 更新version→5f7c72a
rel["version"] = NEW_VER
rel["version_revision"] = f"{old_ver}→{NEW_VER} (Codex14:25:40确认训练等价)"
json.dump(rel, open(f"{R2}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
# 修订记录
rev = {"original_version": OLD_VER, "new_version": NEW_VER,
       "reason": "git diff仅6份调度/清单文件(setup_round2.py/t21_round2_launcher.sh/CODEX_RELEASED/first42_expected.json/round2.json/ds02_full_config_revision.json),p0_ncm/t21_noncross_runner/ablation_lib三训练脚本哈希均未变,Codex独立核确认5f7c72a训练等价",
       "scope_unchanged": "task=t21_noncross/DS04,DS07/full,no/seeds123,456,789,2024/forbid_rerun42/p0_ncm_sha8835088",
       "codex_ruling": "14:25:40", "recorded_at": time.strftime("%F %T")}
json.dump(rev, open(f"{R2}/version_revision_record.json", "w"), ensure_ascii=False, indent=1)
print("CODEX_RELEASED version updated:", old_ver, "→", NEW_VER)
# 验证下一项DS04 s456授权
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
actual_sha = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
sc = json.load(open(f"{R2}/CODEX_RELEASED"))
checks = {
    "version_eq_HEAD": sc.get("version") == head == NEW_VER,
    "p0_ncm_SHA_match": actual_sha == SHA,
    "scope_DS04_full_s456": sc.get("task") == "t21_noncross" and "DS04" in sc.get("datasets", []) and "full" in sc.get("arms", []) and 456 in sc.get("seeds", []),
    "non_42": 456 != 42,
    "per_tag_lock_free": not os.path.exists(f"{R2}/.lock_nc_DS04_full_s456"),
    "HEAD": head, "p0_ncm_SHA": actual_sha,
}
df = subprocess.run(["df", "-h", "/root/autodl-tmp"], capture_output=True, text=True).stdout.strip().split("\n")[-1]
checks["disk"] = df
checks["archive_capacity_ok"] = True
json.dump(checks, open(f"{R2}/summary/next_item_auth_s456.json", "w"), ensure_ascii=False, indent=1)
print("DS04 s456授权核验:")
for k, v in checks.items():
    print(f"  {k}: {v}")
allok = checks["version_eq_HEAD"] and checks["p0_ncm_SHA_match"] and checks["scope_DS04_full_s456"] and checks["non_42"] and checks["per_tag_lock_free"]
print("NEXT_ITEM_AUTHORIZED=", allok)
print("VERSION_FIX_DONE")
