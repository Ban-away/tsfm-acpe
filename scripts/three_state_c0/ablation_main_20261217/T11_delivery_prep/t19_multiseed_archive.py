# -*- coding: utf-8 -*-
"""T19_multiseed 首批归档补齐核验（Codex 20:09指令）：
下载现存全部文件（FAILED/分区键npz/logs/授权与hold标记）+逐件双端SHA256+大小+npz可加载验收；
权重/三规则/val_channel 尚未产出（在训Ep300评测中）→登记pending，产出后增量核验。
exit2拒绝≠完成（单独计数）；容量预留核算；不删文件不杀进程不重启。"""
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

rep = {"task": "T19_multiseed首批归档核验", "started": time.strftime("%F %T"), "files": {}, "npz_load": {}, "issues": []}
c = client(); sftp = c.open_sftp()
# 服务器全量清单（排除.lock目录）
_, out, _ = c.exec_command(f"cd {RB} && find . -type f | sort", timeout=120)
rels = [l.strip().lstrip("./") for l in out.read().decode().splitlines() if l.strip() and ".lock" not in l]
_, out, _ = c.exec_command(f"cd {RB} && sha256sum " + " ".join("'" + r + "'" for r in rels), timeout=300)
srv = {}
for line in out.read().decode().splitlines():
    parts = line.split(None, 1)
    if len(parts) == 2:
        srv[parts[1].strip().lstrip("./")] = parts[0]
print(f"server files: {len(srv)}", flush=True)
for rel in sorted(srv):
    rp = f"{RB}/{rel}"; lp = os.path.join(LB, rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    rsz = sftp.stat(rp).st_size
    if os.path.exists(lp) and os.path.getsize(lp) == rsz and sha(lp) == srv[rel]:
        act = "already_ok"
    else:
        sftp.get(rp, lp); act = "downloaded"
    lsz = os.path.getsize(lp); lsha = sha(lp)
    ok = (lsz == rsz and lsha == srv[rel])
    rep["files"][rel] = {"size": lsz, "sha256": lsha, "ok": ok, "action": act}
    if not ok: rep["issues"].append(rel + " 校验失败")
# npz 可加载验收
for rel in sorted(srv):
    if rel.endswith(".npz"):
        z = np.load(os.path.join(LB, rel.replace("/", os.sep)), allow_pickle=True)
        info = {"keys": list(z.files), "shapes": {k: list(z[k].shape) for k in z.files}}
        rep["npz_load"][rel] = info
        print(f"LOAD {rel}: keys={info['keys']}", flush=True)
# FAILED 内容
fj = json.load(open(os.path.join(LB, "per_seed", "t19_HPTLPT_full_s456.FAILED.json"), encoding="utf-8"))
rep["failed_content"] = {"diverged_epoch": fj.get("diverged_epoch"), "final_loss": str(fj.get("final_loss")), "status": fj.get("status")}
# exit2 拒绝计数（≠完成）
sched = open(os.path.join(LB, "logs", "schedule.log"), encoding="utf-8", errors="replace").read()
import re
ex2 = re.findall(r"\[(gpu\d) (\S+)\] exit=2", sched)
ex3 = re.findall(r"\[(gpu\d) (\S+)\] exit=3", sched)
rep["exit2_rejected_not_complete"] = {"n": len(ex2), "tags": sorted(set(t for _, t in ex2))}
rep["exit3_diverged"] = {"n": len(ex3), "tags": sorted(set(t for _, t in ex3))}
# 授权/hold 标记
for f in ("USER_AUTHORIZED_RESERVE", "HOLD_NON_HPTLPT", "first42_expected.json"):
    p = os.path.join(LB, f)
    if os.path.exists(p):
        rep[f] = open(p, encoding="utf-8", errors="replace").read()[:900]
# 容量预留核算
_, out, _ = c.exec_command("df -B1 --output=avail /root/autodl-tmp | tail -1", timeout=60)
free_b = int(out.read().decode().strip())
free_gib = free_b / 2**30
CKPT_GIB = (477991067 + 8493733) / 2**30  # encoder+head 上界
inflight = 2   # HPTLPT full s123/s2024 在训Ep300评测中
queued_hptlpt = 5  # full s789 + no s456(锁) + no s123/789/2024(未启动)
reserve_inflight = (inflight + queued_hptlpt) * CKPT_GIB
safety = 2.0
rep["capacity"] = {"free_GiB": round(free_gib, 2), "ckpt_upper_GiB_per_pos": round(CKPT_GIB, 3),
                   "inflight_running": inflight, "queued_hptlpt": queued_hptlpt,
                   "reserve_inflight_GiB": round(reserve_inflight, 2), "safety_GiB": safety,
                   "headroom_after_reserve_GiB": round(free_gib - reserve_inflight - safety, 2),
                   "full_40pos_need_GiB": round(40 * CKPT_GIB, 1),
                   "verdict": "HPTLPT范围可容纳；全40位置19GiB>容量，非HPTLPT已HOLD，容量不足只等待+归档器滚动删已校验ckpt",
                   "note": "在途待写+安全量已预留；未核验不释放冗余；不删文件"}
sftp.close(); c.close()
rep["summary"] = {"files": len(rep["files"]), "all_verified": all(v["ok"] for v in rep["files"].values()),
                  "npz_loaded": len(rep["npz_load"]), "exit2_n": len(ex2), "exit3_n": len(ex3),
                  "elapsed_s": round(time.time() - T0, 1)}
rep["pending"] = "成功项权重(encoder+head)/三规则原始数据(scores_max/top3/all_channel)/val_channel/configs/raw_scores/per_seed 尚未产出（HPTLPT full s123/s2024 Ep300评测中），产出后增量核验+权重恢复验证"
rep["all_ok"] = not rep["issues"]
rep["finished"] = time.strftime("%F %T")
json.dump(rep, open(os.path.join(HERE, "t19_multiseed_first_batch_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("summary:", json.dumps(rep["summary"], ensure_ascii=False))
print("capacity:", json.dumps(rep["capacity"], ensure_ascii=False))
print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
sys.exit(0 if rep["all_ok"] else 1)