# -*- coding: utf-8 -*-
"""t11 交付准备：逐组归档 manifest + md5 双遍校验（建立一遍、复核一遍）。
保留原始/失败/可回退版本：FAILED.json（含空哨兵）与 .bak* 全部入册并分类，不删除不改写。
组：G1-G4、P1A、P1B、P1C、T10复算件、E3复用源、DS02复核包。T16/T18未完成不入册。
"""
import json, os, hashlib, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.path.join(ROOT, ".."))
GROUPS = {
    "G1_film_branch": os.path.join(ROOT, "G1_film_branch"),
    "G2_strict_vae": os.path.join(ROOT, "G2_strict_vae"),
    "G3_norm_identity": os.path.join(ROOT, "G3_norm_identity"),
    "G4_mod_position": os.path.join(ROOT, "G4_mod_position"),
    "P1A_strict": os.path.join(ROOT, "P1A_strict"),
    "P1B_entry": os.path.join(ROOT, "P1B_entry"),
    "P1C_event": os.path.join(RES, "P1C_事件级评价与在线稳定性_20261219"),
    "T10_stats_recompute": os.path.join(ROOT, "T10_stats_recompute"),
    "E3_reuse_source": os.path.join(RES, "E3_工况处理四臂"),
    "DS02_review_package": os.path.abspath(os.path.join(RES, "..", "04_实验结果汇总", "DS02_标签与基线复核_20261218")),
}

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def classify(rel):
    n = os.path.basename(rel)
    if n.endswith(".FAILED.json"): return "failed_record"
    if ".bak" in n: return "rollback_version"
    if rel.startswith("raw_scores"): return "raw_scores"
    if rel.startswith("checkpoints"): return "checkpoint"
    if rel.startswith("configs"): return "config"
    if rel.startswith("logs"): return "log"
    if rel.startswith("per_seed"): return "per_seed"
    if rel.startswith("summary"): return "summary"
    if rel.startswith("figures"): return "figure"
    return "other"

def wait_stable(base, stable_s=60, max_wait_s=2400):
    """等待目录内所有文件大小稳定（归档同步进行中时用）。"""
    import time
    t0 = time.time(); last = None; stable_since = None
    while time.time()-t0 < max_wait_s:
        cur = {}
        for dp, _, fns in os.walk(base):
            for fn in fns:
                p = os.path.join(dp, fn)
                try: cur[p] = os.path.getsize(p)
                except OSError: pass
        if cur == last:
            if stable_since is None: stable_since = time.time()
            if time.time()-stable_since >= stable_s:
                return True
        else:
            stable_since = None
        last = cur
        time.sleep(15)
    return False

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    groups = {k: v for k, v in GROUPS.items() if not args or k in args}
    if "--wait-stable" in flags:
        for name, base in groups.items():
            ok = wait_stable(base)
            print(f"{name}: size-stable={'YES' if ok else 'TIMEOUT'}")
            if not ok:
                print("SYNC_TIMEOUT"); return 2
    outdir = os.path.join(HERE, "manifests")
    os.makedirs(outdir, exist_ok=True)
    rp = os.path.join(outdir, "md5_verify_report.json")
    report = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else {"groups": {}}
    report["generated"] = datetime.datetime.now().isoformat(timespec="seconds")
    allok = True
    for name, base in groups.items():
        entries = []
        for dp, _, fns in os.walk(base):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                rel = os.path.relpath(p, base).replace(os.sep, "/")
                entries.append({"path": rel, "bytes": os.path.getsize(p), "md5": md5(p),
                                "class": classify(rel),
                                "empty_failed_sentinel": bool(rel.endswith(".FAILED.json") and os.path.getsize(p) == 0)})
        entries.sort(key=lambda e: e["path"])
        man = {"group": name, "base": base, "n_files": len(entries),
               "total_bytes": sum(e["bytes"] for e in entries),
               "failed_records": [e["path"] for e in entries if e["class"] == "failed_record"],
               "empty_failed_sentinels": [e["path"] for e in entries if e["empty_failed_sentinel"]],
               "rollback_versions": [e["path"] for e in entries if e["class"] == "rollback_version"],
               "files": entries}
        mp = os.path.join(outdir, name + "_manifest.json")
        with open(mp, "w", encoding="utf-8", newline="") as f:
            json.dump(man, f, ensure_ascii=False, indent=1)
        # 复核遍：重读 manifest 并重算 md5 比对
        man2 = json.load(open(mp, encoding="utf-8"))
        bad = []
        for e in man2["files"]:
            p = os.path.join(base, e["path"])
            if not os.path.exists(p) or os.path.getsize(p) != e["bytes"] or md5(p) != e["md5"]:
                bad.append(e["path"])
        ok = not bad
        allok &= ok
        report["groups"][name] = {"n_files": len(entries), "total_MB": round(man["total_bytes"]/1e6, 1),
                                  "verify": "ALL_OK" if ok else "MISMATCH", "bad": bad,
                                  "failed_records": len(man["failed_records"]),
                                  "empty_sentinels": len(man["empty_failed_sentinels"]),
                                  "rollback_versions": len(man["rollback_versions"]),
                                  "verified_at": datetime.datetime.now().isoformat(timespec="seconds")}
        print(f"{name}: {len(entries)} files, {man['total_bytes']/1e6:.1f} MB, verify {'ALL_OK' if ok else 'MISMATCH '+str(bad)}")
    report["all_ok"] = all(g["verify"] == "ALL_OK" for g in report["groups"].values())
    with open(rp, "w", encoding="utf-8", newline="") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("ALL_OK" if report["all_ok"] else "MISMATCH_FOUND")
    return 0 if report["all_ok"] else 1

if __name__ == "__main__":
    sys.exit(main())
