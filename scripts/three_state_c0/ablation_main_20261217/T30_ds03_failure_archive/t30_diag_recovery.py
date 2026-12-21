# -*- coding: utf-8 -*-
"""t30 增量④（Codex 13:41②）：诊断/恢复原件本地归档补齐 + 逐件SHA256核验。
范围：DS04_456_diag（t25：summary+outer_exit+diag_batches全量含last_ckpt+首异常）、
G4_repr_diag（t26：summary+outer_exit+ep1_b0+first_anomaly+last_ckpt）、
T19_unit_holdout/channel_recovery（10×_channel.npz+10×_recovery.json+logs）。
优先小件（JSON/log/npz），后大件（.pt）；逐件大小+SHA256校验；保留原件不修改；不清理服务器。
另核T19恢复scores_max不allclose隔离标记。
"""
import os, sys, json, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

RBASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
DIRS = ["DS04_456_diag", "G4_repr_diag", "T19_unit_holdout/channel_recovery"]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def main():
    rep = {"task": "t30 诊断/恢复原件归档核验", "started": time.strftime("%F %T"), "files": {}, "issues": []}
    c = client(); sftp = c.open_sftp()
    # 服务器清单（size+sha256）：上传清单脚本执行
    inv = os.path.join(HERE, "diag_recovery_server_inventory.jsonl")
    sftp.put(os.path.join(HERE, "t30_diag_inv.py"), "/root/t30_diag_inv.py")
    _, out, err = c.exec_command("/root/miniconda3/bin/python /root/t30_diag_inv.py", timeout=900)
    o = out.read().decode(); e = err.read().decode()
    if "INV_DONE" not in o:
        print("inventory failed:", o, e); return 1
    sftp.get("/root/t30_diag_inv.jsonl", inv)
    entries = [json.loads(l) for l in open(inv, encoding="utf-8")]
    print(f"server inventory: {len(entries)} files, {sum(x['size'] for x in entries)/1e9:.2f} GB", flush=True)
    # 优先小件后大件
    entries.sort(key=lambda x: (x["rel"].endswith(".pt"), x["size"]))
    for i, en in enumerate(entries):
        rel = en["rel"]; rp = f"{RBASE}/{rel}"; lp = os.path.join(MIRROR, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        if os.path.exists(lp) and os.path.getsize(lp) == en["size"] and sha256(lp) == en["sha256"]:
            act = "already_ok"
        else:
            t0 = time.time()
            sftp.get(rp, lp)
            act = f"downloaded_{time.time()-t0:.0f}s"
        lsz = os.path.getsize(lp); lsha = sha256(lp)
        ok = (lsz == en["size"] and lsha == en["sha256"])
        rep["files"][rel] = {"size": lsz, "sha256": lsha, "ok": ok, "action": act}
        if not ok: rep["issues"].append(rel + " 校验失败")
        if (i+1) % 25 == 0 or rel.endswith(".pt") or not ok:
            print(f"[{i+1}/{len(entries)}] {'OK' if ok else 'FAIL'} {rel} ({lsz} B, {act})", flush=True)
    sftp.close(); c.close()
    # 内容核验：首异常/隔离标记/恢复allclose
    checks = {}
    fa = os.path.join(MIRROR, "G4_repr_diag", "diag_batches", "diag_G4_repr_s42_first_anomaly.json")
    if os.path.exists(fa):
        j = json.load(open(fa, encoding="utf-8"))
        checks["G4_first_anomaly"] = {k: j.get(k) for k in ("epoch", "batch", "batch_idx", "ep", "b", "loss", "reason") if k in j}
        checks["G4_first_anomaly_keys"] = list(j.keys())[:15]
    iso = os.path.join(MIRROR, "DS04_456_diag", "summary", "diag_duplicate_launch_isolation.json")
    if os.path.exists(iso):
        checks["DS04_duplicate_launch_isolation"] = json.load(open(iso, encoding="utf-8"))
    rec_markers = {}
    cr = os.path.join(MIRROR, "T19_unit_holdout", "channel_recovery")
    for v in ("HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"):
        for arm in ("full", "no"):
            p = os.path.join(cr, f"t19_{v}_{arm}_s42_recovery.json")
            if os.path.exists(p):
                j = json.load(open(p, encoding="utf-8"))
                keys = {k: j[k] for k in j if any(t in k.lower() for t in ("allclose", "isolat", "scores_max", "match", "status"))}
                rec_markers[f"{v}_{arm}"] = keys or {"keys": list(j.keys())[:12]}
    checks["T19_recovery_markers"] = rec_markers
    rep["content_checks"] = checks
    rep["summary"] = {"n_files": len(rep["files"]), "n_ok": sum(1 for v in rep["files"].values() if v["ok"]),
                      "bytes": sum(v["size"] for v in rep["files"].values())}
    rep["all_ok"] = not rep["issues"] and rep["summary"]["n_ok"] == len(entries)
    rep["finished"] = time.strftime("%F %T")
    json.dump(rep, open(os.path.join(HERE, "t30_diag_recovery_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("summary:", rep["summary"])
    print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"])[:500])
    return 0 if rep["all_ok"] else 1

if __name__ == "__main__":
    sys.exit(main())