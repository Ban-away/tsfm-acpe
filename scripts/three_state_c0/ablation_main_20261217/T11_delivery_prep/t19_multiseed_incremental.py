# -*- coding: utf-8 -*-
"""T19_multiseed 增量归档（首批成功项 s123/s2024/s789）：
下载差集+双端SHA256+大小+npz可加载（三规则/val_channel键核查）+权重恢复核验（torch load encoder 170键+head）。
KeyError'items'事件核查：per_seed完整性+崩溃点影响范围。不删文件。"""
import os, sys, json, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

RB = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_multiseed"
LB = os.path.join(MIRROR, "T19_multiseed")
T0 = time.time()

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

rep = {"task": "T19_multiseed增量归档+恢复核验", "started": time.strftime("%F %T"), "files": {}, "npz_load": {}, "weight_recovery": {}, "issues": []}
c = client(); sftp = c.open_sftp()
_, out, _ = c.exec_command(f"cd {RB} && find . -type f | sort", timeout=120)
rels = [l.strip().lstrip("./") for l in out.read().decode().splitlines() if l.strip() and ".lock" not in l]
_, out, _ = c.exec_command(f"cd {RB} && sha256sum " + " ".join("'" + r + "'" for r in rels), timeout=600)
srv = {}
for line in out.read().decode().splitlines():
    parts = line.split(None, 1)
    if len(parts) == 2:
        srv[parts[1].strip().lstrip("./")] = parts[0]
print(f"server files: {len(srv)}", flush=True)
new = 0
for rel in sorted(srv):
    rp = f"{RB}/{rel}"; lp = os.path.join(LB, rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    rsz = sftp.stat(rp).st_size
    if os.path.exists(lp) and os.path.getsize(lp) == rsz and sha(lp) == srv[rel]:
        act = "already_ok"
    else:
        t0 = time.time(); sftp.get(rp, lp); act = f"downloaded_{time.time()-t0:.0f}s"; new += 1
    lsz = os.path.getsize(lp); lsha = sha(lp)
    ok = (lsz == rsz and lsha == srv[rel])
    rep["files"][rel] = {"size": lsz, "sha256": lsha, "ok": ok, "action": act}
    if not ok: rep["issues"].append(rel + " 校验失败")
    if act != "already_ok": print(("OK " if ok else "FAIL ") + rel + f" ({lsz} B, {act})", flush=True)
# npz 可加载 + 键核查
for rel in sorted(srv):
    if rel.endswith(".npz"):
        z = np.load(os.path.join(LB, rel.replace("/", os.sep)), allow_pickle=True)
        keys = list(z.files)
        info = {"keys": keys[:12], "n_keys": len(keys)}
        if rel.startswith("raw_scores/"):
            info["n"] = int(len(z[keys[0]]))
            for need in ("scores_max", "top3", "all_channel", "val_channel", "y", "yl", "units", "wt"):
                info["has_" + need] = need in z.files
        rep["npz_load"][rel] = info
# 权重恢复核验
import torch
for tag in ("t19_HPTLPT_full_s123", "t19_HPTLPT_full_s2024", "t19_HPTLPT_full_s789"):
    ep = os.path.join(LB, "checkpoints", tag + ".encoder.pt")
    hp = os.path.join(LB, "checkpoints", tag + ".head.pt")
    if os.path.exists(ep) and os.path.exists(hp):
        enc = torch.load(ep, map_location="cpu", weights_only=True)
        head = torch.load(hp, map_location="cpu", weights_only=False)
        n_par = sum(int(v.numel()) for v in enc.values() if hasattr(v, "numel"))
        rep["weight_recovery"][tag] = {
            "encoder_keys": len(enc), "encoder_params": n_par,
            "head_keys": len(head.get("head", {})),
            "head_meta": {k: head.get(k) for k in ("seed", "commit", "ns", "dm", "win", "lat")},
            "loadable": True}
        print(f"WEIGHT {tag}: enc keys={len(enc)} params={n_par/1e6:.1f}M head keys={len(head.get('head', {}))}", flush=True)
# per_seed 完整性 + KeyError 影响
for tag in ("t19_HPTLPT_full_s123", "t19_HPTLPT_full_s2024", "t19_HPTLPT_full_s789"):
    p = os.path.join(LB, "per_seed", tag + ".json")
    if os.path.exists(p):
        j = json.load(open(p, encoding="utf-8"))
        pe = j.get("p1a_eval") or {}
        rep.setdefault("per_seed_check", {})[tag] = {
            "keys_n": len(j), "converged": j.get("converged"), "composite5": pe.get("composite5"),
            "has_p1a_eval": bool(pe), "threshold": pe.get("threshold_p99")}
sftp.close(); c.close()
rep["summary"] = {"server_files": len(srv), "new_downloaded": new,
                  "all_verified": all(v["ok"] for v in rep["files"].values()),
                  "npz_loaded": len(rep["npz_load"]), "weights_recovered": len(rep["weight_recovery"]),
                  "elapsed_s": round(time.time() - T0, 1)}
rep["all_ok"] = not rep["issues"]
rep["finished"] = time.strftime("%F %T")
json.dump(rep, open(os.path.join(HERE, "t19_multiseed_incremental_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("summary:", json.dumps(rep["summary"], ensure_ascii=False))
print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
sys.exit(0 if rep["all_ok"] else 1)