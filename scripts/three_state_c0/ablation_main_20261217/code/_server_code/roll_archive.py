# -*- coding: utf-8 -*-
"""t8 滚动中间归档：每15min把G6/G5新终态run归档本地，校验后删服务器ckpt释放磁盘。
轻量件(config/log/npz/per_seed)保留服务器；ckpt归档本地后服务器删除。
用法: python roll_archive.py [小时数=20]"""
import os, sys, json, time, hashlib, paramiko

HOST, PORT, USER = "connect.nmb2.seetacloud.com", 37689, "root"
ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
LOCAL = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MANIFEST = os.path.join(LOCAL, "_roll_archive_manifest.json")
HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
GROUPS = {"G6_unseen_conditions": "g6_", "G5_cross_dataset": "",
          "T16_matched": "t16_", "P1A_strict": "p1a_", "P1B_entry": "p1b_",
          "T18_pointwise": "t18_"}

def conn():
    for i in range(5):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=USER, password=os.environ["SSHPASS"],
                      timeout=30, allow_agent=False, look_for_keys=False)
            return c
        except Exception as e:
            if i == 4: raise
            time.sleep(30)

def load_manifest():
    if os.path.exists(MANIFEST):
        return json.load(open(MANIFEST, encoding="utf-8"))
    return {}

def save_manifest(m):
    json.dump(m, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

def remote_run(c, cmd):
    _, o, e = c.exec_command(cmd, timeout=120)
    return o.read().decode("utf-8", "replace")

t_end = time.time() + HOURS * 3600
cycle = 0
while time.time() < t_end:
    cycle += 1
    try:
        c = conn(); sftp = c.open_sftp()
        m = load_manifest()
        newly = []
        for grp, pref in GROUPS.items():
            rdir = f"{ROOT}/{grp}"
            listing = remote_run(c, f"ls {rdir}/per_seed/ 2>/dev/null")
            tags = set()
            for fn in listing.split():
                if fn.endswith(".FAILED.json"):
                    tags.add(fn[:-len(".FAILED.json")])
                elif fn.endswith(".json"):
                    tags.add(fn[:-len(".json")])
            for tag in sorted(tags):
                key = f"{grp}/{tag}"
                if key in m and m[key].get("complete"):
                    continue
                failed = False
                try:
                    sftp.stat(f"{rdir}/per_seed/{tag}.FAILED.json"); failed = True
                except FileNotFoundError:
                    pass
                files = []
                if failed:
                    files = [("per_seed", f"{tag}.FAILED.json"), ("logs", f"{tag}.log")]
                else:
                    files = [("per_seed", f"{tag}.json"), ("configs", f"{tag}.json"),
                             ("logs", f"{tag}.log"), ("raw_scores", f"{tag}.npz"),
                             ("checkpoints", f"{tag}.head.pt"), ("checkpoints", f"{tag}.encoder.pt")]
                ok = True
                for sub, fn in files:
                    rp = f"{rdir}/{sub}/{fn}"
                    lp = os.path.join(LOCAL, grp, sub, fn)
                    try:
                        rs = sftp.stat(rp).st_size
                    except FileNotFoundError:
                        if sub == "checkpoints":
                            continue   # ckpt可能已被前轮删除
                        ok = False; break
                    os.makedirs(os.path.dirname(lp), exist_ok=True)
                    if os.path.exists(lp) and os.path.getsize(lp) == rs:
                        continue
                    sftp.get(rp, lp)
                    if os.path.getsize(lp) != rs:
                        ok = False; break
                if not ok:
                    print(f"[{cycle}] INCOMPLETE {key}, retry next cycle", flush=True)
                    continue
                # ckpt 本地归档备份（取回+md5校验，保留本地副本）；服务器原件非必要不删，
                # 仅当磁盘空闲缓冲<8G时才删已校验归档的服务器ckpt腾空间（用户2026-12-19指示）。
                prev = m.get(key, {})
                ck_deleted = prev.get("ckpt_deleted", False)
                ck_archived = prev.get("ckpt_archived", False)
                if not failed and grp in GROUPS and not ck_deleted:
                    try:
                        free_g = int(remote_run(c, "df -B1 --output=avail /root/autodl-tmp | tail -1").strip()) / 1e9
                    except Exception:
                        free_g = 999.0   # 查询失败保守保留服务器
                    all_archived = True; all_deleted = True
                    for ckfn in [f"{tag}.head.pt", f"{tag}.encoder.pt"]:
                        rp = f"{rdir}/checkpoints/{ckfn}"
                        lp = os.path.join(LOCAL, grp, "checkpoints", ckfn)
                        try:
                            rsz = sftp.stat(rp).st_size
                        except FileNotFoundError:
                            continue   # 服务器无此件（head-only旧run或已删）
                        if not (os.path.exists(lp) and os.path.getsize(lp) == rsz):
                            all_archived = False; all_deleted = False; continue   # 未取回,下轮
                        if not ck_archived:
                            try:
                                smd = remote_run(c, f"md5sum {rp}").split()[0]
                                h = hashlib.md5()
                                with open(lp, "rb") as fh:
                                    for b in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                                        h.update(b)
                                if smd != h.hexdigest():
                                    print(f"[{cycle}] MD5_MISMATCH {key}/{ckfn}, keep server", flush=True)
                                    all_archived = False; all_deleted = False; continue
                            except Exception as e:
                                print(f"[{cycle}] md5 err {key}/{ckfn}: {e}", flush=True)
                                all_archived = False; all_deleted = False; continue
                        # 本地已校验：磁盘紧张才删服务器原件
                        if free_g < 8.0:
                            sftp.remove(rp)
                        else:
                            all_deleted = False   # 磁盘充足,保留服务器原件
                    ck_archived = all_archived
                    ck_deleted = all_deleted
                    if ck_archived:
                        try:
                            with sftp.open(f"{rdir}/checkpoints/{tag}.ckpt_archived", "w") as fh:
                                fh.write(time.strftime("%F %T") + f" free={free_g:.1f}G deleted={ck_deleted}")
                        except Exception:
                            pass
                m[key] = {"complete": True, "failed_run": failed, "ckpt_deleted": ck_deleted,
                          "ckpt_archived": ck_archived, "archived_at": time.strftime("%F %T")}
                newly.append(key)
                save_manifest(m)
        # 附带轻量汇总件
        for grp in GROUPS:
            for sub in ["summary", "logs"]:
                rsub = f"{ROOT}/{grp}/{sub}"
                for fn in remote_run(c, f"ls {rsub} 2>/dev/null").split():
                    if not (fn.endswith(".json") or fn.endswith(".log") or fn.endswith(".md")):
                        continue
                    rp = f"{rsub}/{fn}"; lp = os.path.join(LOCAL, grp, sub, fn)
                    try:
                        rs = sftp.stat(rp).st_size
                    except FileNotFoundError:
                        continue
                    if os.path.exists(lp) and os.path.getsize(lp) == rs:
                        continue
                    os.makedirs(os.path.dirname(lp), exist_ok=True)
                    sftp.get(rp, lp)
        df = remote_run(c, "df -h /root/autodl-tmp | tail -1")
        # 同步manifest到服务器（供trial_check_g6归档感知）
        try:
            sftp.put(MANIFEST, f"{ROOT}/G6_unseen_conditions/archive_manifest.json")
        except Exception as e:
            print(f"manifest sync warn: {e}", flush=True)
        n_done = sum(1 for v in m.values() if v.get("complete"))
        print(f"[{cycle}] {time.strftime('%H:%M:%S')} archived_total={n_done} newly={newly} disk={df.strip()}", flush=True)
        sftp.close(); c.close()
        # G6 40run + G5 4run 全归档且ckpt清理完 → 提前结束
        g6n = sum(1 for k, v in m.items() if k.startswith("G6") and v.get("complete"))
        if g6n >= 40:
            print("ALL_G6_ARCHIVED", flush=True)
            break
    except Exception as e:
        print(f"[{cycle}] cycle error: {e}", flush=True)
    time.sleep(900)
print("ROLL_ARCHIVE_EXIT", flush=True)
