# -*- coding: utf-8 -*-
"""t11紧急差集补齐（Codex 17:38）：T17 supplement_eval 扩展（5折×3种子）本地补齐。
下载缺失件+双端SHA256/大小核验+npz可加载验收+15tag×3种子指标提取。不删文件不新增计算。"""
import os, sys, json, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

RB = "/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo/supplement_eval"
LB = os.path.join(MIRROR, "T17_loo", "supplement_eval")
T0 = time.time()

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

rep = {"task": "T17补评扩展差集补齐", "started": time.strftime("%F %T"), "files": {}, "npz_load": {}, "issues": []}
c = client(); sftp = c.open_sftp()
# 服务器最终目录清单+哈希
_, out, _ = c.exec_command(f"cd {RB} && sha256sum * && echo ===SIZES=== && ls -l", timeout=180)
txt = out.read().decode()
hash_part, size_part = txt.split("===SIZES===")
srv = {}
for line in hash_part.splitlines():
    parts = line.split()
    if len(parts) == 2:
        srv[parts[1]] = parts[0]
sizes = {}
for line in size_part.splitlines():
    parts = line.split()
    if len(parts) >= 9 and parts[-1] in srv:
        sizes[parts[-1]] = int(parts[4])
print(f"server supplement_eval: {len(srv)} files", flush=True)
missing = [f for f in sorted(srv) if not os.path.exists(os.path.join(LB, f))]
changed = [f for f in sorted(srv) if os.path.exists(os.path.join(LB, f)) and
           (os.path.getsize(os.path.join(LB, f)) != sizes.get(f, -1) or sha(os.path.join(LB, f)) != srv[f])]
print(f"missing={len(missing)} changed={len(changed)}", flush=True)
for f in missing + changed:
    lp = os.path.join(LB, f)
    sftp.get(f"{RB}/{f}", lp)
    lsz = os.path.getsize(lp); lsha = sha(lp)
    ok = (lsha == srv[f] and lsz == sizes.get(f, lsz))
    rep["files"][f] = {"size": lsz, "sha256": lsha, "server_sha256": srv[f], "ok": ok,
                       "action": "downloaded" if f in missing else "refreshed"}
    if not ok: rep["issues"].append(f + " 校验失败")
    print(("OK " if ok else "FAIL ") + f + f" ({lsz} B)", flush=True)
# 既有本地件也全量复核（双端）
for f in sorted(srv):
    if f in rep["files"]: continue
    lp = os.path.join(LB, f)
    lsha = sha(lp); lsz = os.path.getsize(lp)
    ok = (lsha == srv[f] and lsz == sizes.get(f, lsz))
    rep["files"][f] = {"size": lsz, "sha256": lsha, "server_sha256": srv[f], "ok": ok, "action": "already_ok"}
    if not ok: rep["issues"].append(f + " 既有件校验失败")
# npz 可加载验收
for f in sorted(srv):
    if f.endswith("_leaveout.npz"):
        z = np.load(os.path.join(LB, f), allow_pickle=True)
        keys = list(z.files)
        need = {"units", "wt", "y", "yl", "scores_max", "channel_residual"}
        info = {"keys": keys, "required_present": sorted(need & set(keys)), "required_missing": sorted(need - set(keys)),
                "n": int(len(z["scores_max"])) if "scores_max" in z.files else None}
        rep["npz_load"][f] = info
        if need - set(keys): rep["issues"].append(f + " 缺键 " + str(need - set(keys)))
        print(f"LOAD {f}: n={info['n']} keys_ok={not info['required_missing']}", flush=True)
# 15tag×3种子指标
metrics = {}
for u in (2, 5, 10, 16, 18):
    for s in (42, 123, 456):
        f = f"t17_loo_leave{u}_full_s{s}_supp.json"
        p = os.path.join(LB, f)
        if os.path.exists(p):
            j = json.load(open(p, encoding="utf-8"))
            le = j.get("leaveout_eval", {})
            metrics[f"leave{u}_s{s}"] = {"composite5": le.get("composite5"), "auc_late": le.get("auc_late"),
                                          "auc_full": le.get("auc_full"), "n_leaveout_windows": j.get("n_leaveout_windows"),
                                          "grid_match": j.get("grid_match")}
        else:
            rep["issues"].append(f + " 缺失")
rep["metrics_15tag_3seed"] = metrics
sftp.close(); c.close()
rep["summary"] = {"server_files": len(srv), "downloaded": len(missing), "refreshed": len(changed),
                  "all_verified": all(v["ok"] for v in rep["files"].values()),
                  "npz_n": len(rep["npz_load"]), "metrics_n": len(metrics),
                  "elapsed_s": round(time.time() - T0, 1)}
rep["all_ok"] = not rep["issues"]
rep["finished"] = time.strftime("%F %T")
json.dump(rep, open(os.path.join(HERE, "t17_supplement_ext_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("summary:", json.dumps(rep["summary"], ensure_ascii=False))
print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
sys.exit(0 if rep["all_ok"] else 1)