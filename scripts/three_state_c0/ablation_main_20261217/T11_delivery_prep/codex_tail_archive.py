# -*- coding: utf-8 -*-
"""Codex接管范围归档（20:40/20:49指令）：codex_tail_20261221（服务器→本地差集+SHA）
+ round7_DS08c 放行件 + T33 codex_raw 本地SHA清单。不碰T19_multiseed（urgent任务在跑防冲突）。"""
import os, sys, json, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.path.join(MIRROR, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

RB = "/root/autodl-tmp/code/runs/ablation_main_20261217"
T0 = time.time()

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

rep = {"task": "codex_tail/round7/T33归档核验", "started": time.strftime("%F %T"), "files": {}, "issues": []}
c = client(); sftp = c.open_sftp()
def sync_dir(grp, exclude=("__pycache__",)):
    _, out, _ = c.exec_command(f"cd {RB}/{grp} && find . -type f | sort", timeout=120)
    rels = [l.strip().lstrip("./") for l in out.read().decode().splitlines()
            if l.strip() and not any(x in l for x in exclude)]
    _, out, _ = c.exec_command(f"cd {RB}/{grp} && sha256sum " + " ".join("'" + r + "'" for r in rels), timeout=300)
    srv = {}
    for line in out.read().decode().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            srv[parts[1].strip().lstrip("./")] = parts[0]
    for rel in sorted(srv):
        rp = f"{RB}/{grp}/{rel}"; lp = os.path.join(MIRROR, grp, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        rsz = sftp.stat(rp).st_size
        if os.path.exists(lp) and os.path.getsize(lp) == rsz and sha(lp) == srv[rel]:
            act = "already_ok"
        else:
            sftp.get(rp, lp); act = "downloaded"
        ok = (os.path.getsize(lp) == rsz and sha(lp) == srv[rel])
        rep["files"][grp + "/" + rel] = {"size": os.path.getsize(lp), "sha256": srv[rel], "ok": ok, "action": act}
        if not ok: rep["issues"].append(grp + "/" + rel)
        if act != "already_ok": print(("OK " if ok else "FAIL ") + grp + "/" + rel, flush=True)
    return len(srv)

n1 = sync_dir("codex_tail_20261221")
n2 = sync_dir("T21_noncross_round7_DS08c")
sftp.close(); c.close()
# T33 本地 SHA 清单（codex_raw + T33目录全部文本）
t33base = os.path.join(RES, "P1离线补充分析_固定FPR分阶段_20261220", "T33_MUSE留负荷")
t33 = {}
for dp, dns, fns in os.walk(t33base):
    dns[:] = [d for d in dns if d != "__pycache__"]
    for fn in sorted(fns):
        p = os.path.join(dp, fn)
        rel = os.path.relpath(p, t33base).replace(os.sep, "/")
        t33[rel] = {"size": os.path.getsize(p), "sha256": sha(p)}
rep["T33_local_inventory"] = t33
# folds 准确率复核
import csv, collections
rows = list(csv.DictReader(open(os.path.join(t33base, "codex_raw_20261221", "folds.csv"), encoding="utf-8-sig")))
by = collections.defaultdict(list)
for r in rows: by[r["mode"]].append(float(r["accuracy"]))
rep["T33_accuracy_check"] = {m: {"folds": len(v), "mean": sum(v)/len(v), "min": min(v), "max": max(v)} for m, v in sorted(by.items())}
rep["summary"] = {"codex_tail_files": n1, "round7_files": n2, "t33_files": len(t33),
                  "all_verified": all(v["ok"] for v in rep["files"].values()), "elapsed_s": round(time.time()-T0, 1)}
rep["all_ok"] = not rep["issues"]
rep["finished"] = time.strftime("%F %T")
json.dump(rep, open(os.path.join(HERE, "codex_tail_archive_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("summary:", json.dumps(rep["summary"], ensure_ascii=False))
print("T33 accuracy:", json.dumps(rep["T33_accuracy_check"], ensure_ascii=False))
print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
sys.exit(0 if rep["all_ok"] else 1)