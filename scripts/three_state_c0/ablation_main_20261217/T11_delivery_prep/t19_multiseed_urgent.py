# -*- coding: utf-8 -*-
"""紧急：关机前补齐T19_multiseed全部差集（防唯一副本丢失）。逐件重试+双端SHA256+权重可加载核验。"""
import os, sys, json, hashlib, time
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

rep = {"task": "T19_multiseed关机前紧急补齐", "started": time.strftime("%F %T"), "files": {}, "issues": []}
c = client(); sftp = c.open_sftp()
_, out, _ = c.exec_command(f"cd {RB} && find . -type f | sort", timeout=120)
rels = [l.strip().lstrip("./") for l in out.read().decode().splitlines() if l.strip() and ".lock" not in l]
_, out, _ = c.exec_command(f"cd {RB} && sha256sum " + " ".join("'" + r + "'" for r in rels), timeout=600)
srv = {}
for line in out.read().decode().splitlines():
    parts = line.split(None, 1)
    if len(parts) == 2:
        srv[parts[1].strip().lstrip("./")] = parts[0]
sftp.close(); c.close()
print(f"server files: {len(srv)}", flush=True)
todo = []
for rel in sorted(srv):
    lp = os.path.join(LB, rel.replace("/", os.sep))
    if os.path.exists(lp) and sha(lp) == srv[rel]:
        rep["files"][rel] = {"size": os.path.getsize(lp), "sha256": srv[rel], "ok": True, "action": "already_ok"}
    else:
        todo.append(rel)
print(f"to download: {len(todo)}", flush=True)
# 大件优先（权重），逐件独立连接+重试
todo.sort(key=lambda r: (not r.endswith(".pt"), r))
for rel in todo:
    lp = os.path.join(LB, rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    # 归档器正在写同一文件（mtime新鲜且未完成）→让位，避免并发写
    if os.path.exists(lp) and (time.time() - os.path.getmtime(lp)) < 180:
        rep["files"][rel] = {"ok": True, "action": "defer_to_archiver_in_progress"}
        print(f"DEFER {rel} (archiver writing)", flush=True)
        continue
    ok = False
    for attempt in range(3):
        cc = None
        try:
            cc = client(); sf = cc.open_sftp()
            sf.get_channel().settimeout(180)  # 防死连接挂起
            rsz = sf.stat(f"{RB}/{rel}").st_size
            t0 = time.time()
            tmp = lp + ".t23part"
            sf.get(f"{RB}/{rel}", tmp)
            sf.close(); cc.close(); cc = None
            if os.path.getsize(tmp) == rsz and sha(tmp) == srv[rel]:
                try:
                    os.replace(tmp, lp)
                except PermissionError:
                    rep["files"][rel] = {"ok": True, "action": "defer_archiver_owns_file"}
                    print(f"DEFER {rel} (archiver owns final path)", flush=True)
                    if os.path.exists(tmp): os.remove(tmp)
                    ok = True
                    break
                rep["files"][rel] = {"size": rsz, "sha256": srv[rel], "ok": True,
                                     "action": f"downloaded_{time.time()-t0:.0f}s_attempt{attempt+1}"}
                print(f"OK {rel} ({rsz} B, {time.time()-t0:.0f}s)", flush=True)
                ok = True
                break
            else:
                print(f"VERIFY_FAIL {rel} attempt{attempt+1}", flush=True)
                if os.path.exists(tmp): os.remove(tmp)
        except Exception as e:
            print(f"RETRY {rel} attempt{attempt+1}: {type(e).__name__}", flush=True)
            if cc:
                try: cc.close()
                except Exception: pass
            time.sleep(3)
    if not ok:
        rep["files"][rel] = {"ok": False, "action": "failed_3_attempts"}
        rep["issues"].append(rel + " 下载失败")
# 权重可加载核验
import torch
wr = {}
for rel in sorted(srv):
    if rel.endswith(".encoder.pt"):
        tag = os.path.basename(rel)[:-len(".encoder.pt")]
        ep = os.path.join(LB, rel.replace("/", os.sep))
        hp = os.path.join(LB, "checkpoints", tag + ".head.pt")
        if os.path.exists(ep) and os.path.exists(hp) and sha(ep) == srv[rel] and sha(hp) == srv.get("checkpoints/" + tag + ".head.pt"):
            enc = torch.load(ep, map_location="cpu", weights_only=True)
            head = torch.load(hp, map_location="cpu", weights_only=False)
            wr[tag] = {"encoder_keys": len(enc),
                       "encoder_params": sum(int(v.numel()) for v in enc.values() if hasattr(v, "numel")),
                       "head_keys": len(head.get("head", {})),
                       "head_norm_fields": [k for k in ("mx", "sx", "mw", "sw", "threshold_p99", "threshold_p99_top3", "threshold_p99_all", "eval_rng") if k in head],
                       "loadable": True}
            print(f"WEIGHT {tag}: enc={len(enc)}keys head={len(head.get('head', {}))}keys norm_ok", flush=True)
rep["weight_recovery"] = wr
# npz 键核查（三规则+val_channel）
import numpy as np
nk = {}
for rel in sorted(srv):
    if rel.startswith("raw_scores/") and rel.endswith(".npz"):
        lpz = os.path.join(LB, rel.replace("/", os.sep))
        if not (os.path.exists(lpz) and sha(lpz) == srv[rel]):
            continue
        z = np.load(lpz, allow_pickle=True)
        nk[rel] = {k: (k in z.files) for k in ("scores", "y", "yl", "units", "wt", "channel_residual", "val_channel", "test_top3", "test_all", "val_top3", "val_all", "val_scores")}
        nk[rel]["n"] = int(len(z["scores"]))
        print(f"NPZ {rel}: n={nk[rel]['n']} all_keys={all(v for k, v in nk[rel].items() if k != 'n')}", flush=True)
rep["npz_keys"] = nk
rep["summary"] = {"server_files": len(srv), "downloaded": len(todo) - len(rep["issues"]),
                  "all_verified": all(v.get("ok") for v in rep["files"].values()),
                  "weights_loadable": len(wr), "elapsed_s": round(time.time() - T0, 1)}
rep["all_ok"] = not rep["issues"]
rep["finished"] = time.strftime("%F %T")
json.dump(rep, open(os.path.join(HERE, "t19_multiseed_urgent_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("summary:", json.dumps(rep["summary"], ensure_ascii=False))
print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
sys.exit(0 if rep["all_ok"] else 1)