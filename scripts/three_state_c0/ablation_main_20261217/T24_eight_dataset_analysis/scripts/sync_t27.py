# -*- coding: utf-8 -*-
"""T27增量同步：T21_noncross_round2 DS04/DS07 789/2024配对。保留旧快照（不覆盖已有文件），
md5校验已有文件，增量下载缺失npz/per_seed/p1a_eval/configs，写sync_manifest_t27.json。"""
import os, sys, io, json, hashlib
import paramiko
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HOST, PORT, USER = "connect.nmb2.seetacloud.com", 37689, "root"
PWD = os.environ["SSHPASS"]
LOCAL = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\主配置消融_20261217\T21_noncross_round2"
REMOTE = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round2"
OUT = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\P1离线补充分析_固定FPR分阶段_20261220"

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30, allow_agent=False, look_for_keys=False)
# 服务器md5（raw_scores/per_seed/configs中DS04/DS07的789/2024文件）
cmd = ("cd " + REMOTE + " && md5sum raw_scores/nc_DS0*_s789.npz raw_scores/nc_DS0*_s2024.npz "
       "per_seed/nc_DS0*_s789*.json per_seed/nc_DS0*_s2024*.json configs/nc_DS0*_s789.json configs/nc_DS0*_s2024.json 2>/dev/null")
_, out, _ = c.exec_command(cmd, timeout=120)
server_md5 = {}
for line in out.read().decode().splitlines():
    parts = line.split()
    if len(parts) == 2: server_md5[parts[1]] = parts[0]
sftp = c.open_sftp()
manifest = {"existing_verified": [], "existing_mismatch": [], "downloaded": [], "already_present_skip": []}
for rel, smd5 in sorted(server_md5.items()):
    lp = os.path.join(LOCAL, rel.replace("/", os.sep))
    if os.path.exists(lp):
        lmd5 = md5(lp)
        if lmd5 == smd5:
            manifest["existing_verified"].append({"file": rel, "md5": lmd5})
        else:
            manifest["existing_mismatch"].append({"file": rel, "local": lmd5, "server": smd5})
        continue
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    sftp.get(REMOTE + "/" + rel, lp)
    lmd5 = md5(lp)
    ok = lmd5 == smd5
    manifest["downloaded"].append({"file": rel, "md5": lmd5, "match": ok, "bytes": os.path.getsize(lp)})
    if not ok: manifest["existing_mismatch"].append({"file": rel, "local": lmd5, "server": smd5})
sftp.close(); c.close()
manifest["n_server_files"] = len(server_md5)
manifest["all_ok"] = not manifest["existing_mismatch"] and all(d["match"] for d in manifest["downloaded"])
json.dump(manifest, open(os.path.join(OUT, "sync_manifest_t27.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("server files:", len(server_md5), "existing verified:", len(manifest["existing_verified"]),
      "downloaded:", len(manifest["downloaded"]), "mismatch:", len(manifest["existing_mismatch"]))
for d in manifest["downloaded"]: print("  +", d["file"], d["bytes"], "match", d["match"])
for m in manifest["existing_mismatch"]: print("  MISMATCH", m)
print("ALL_OK:", manifest["all_ok"])