# -*- coding: utf-8 -*-
"""t30: DS03_no_s456失败三件归档 + 日志双写损坏标注 + 缓存日志过期核查。
①三件（log/FAILED/outer_exit）按远端SHA256归档+逐件校验（FAILED已在本地则校验）
②DS01/DS03终态日志UTF8断裂扫描：保留原件不拼造，标注损坏状态
③round5/6本地缓存日志 vs 服务器SHA：过期重取（在训日志为快照，终态日志严格校验）
④roll_archive失败分支覆盖核查（现仅FAILED.json，captain待修）
⑤manifest仅追加supp_t30，不重置complete；不清理任何副本
"""
import os, sys, json, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

RBASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
MANIFEST = os.path.join(MIRROR, "_roll_archive_manifest.json")
R5 = "T21_noncross_round5_DS01"; R6 = "T21_noncross_round6_N1"

TRIO = {  # 服务器05:3x实测
    f"{R6}/logs/nc_DS03_no_s456.log": (811, "44b440cfe2de9c7e13fa39c5bbf8ba0a659fac7c9e810b4b1c625048b9eb1140"),
    f"{R6}/per_seed/nc_DS03_no_s456.FAILED.json": (3802, "e39af795c22f7507bd6e57317c54d075c6a9966cf196015186bd3a61632fc79c"),
    f"{R6}/per_seed/nc_DS03_no_s456.outer_exit.json": (212, "93d43aa773d3267545fd0fcca8b6e2667bbedf212791fdae529f911cb30e4cee"),
}
TERMINAL_LOGS = {  # 终态日志（round5全8 + round6 full×2），服务器实测SHA
    f"{R5}/logs/nc_DS01_full_s123.log": (1466, "0fccc6dd554b77dab5b4c5efa603c656c188bae52c59165090ac5b9ce64e1ed6"),
    f"{R5}/logs/nc_DS01_full_s456.log": (1463, "08d0b1015fea2752abd22cec2a7affcc34c0b38b78d3a1485da39fc79d983ab4"),
    f"{R5}/logs/nc_DS01_full_s789.log": (1465, "ae60079eea7ba0bacba80afde261589a8f3f6b960c8cf3cb55f607eeb2323c61"),
    f"{R5}/logs/nc_DS01_full_s2024.log": (1464, "615110bddf3e281ea5133a9ca76c381361eb626499bf72f48db0667269c1197f"),
    f"{R5}/logs/nc_DS01_no_s123.log": (1469, "d42a1f26f3319a9b52882c67d600fcb389ee2b1aa19a53a5b25d6ff7e28da046"),
    f"{R5}/logs/nc_DS01_no_s2024.log": (1468, "6e2c8476e21f1aa5f88ec9a818a789df9092b9b3fff98f8b4c75e345ea1dc750"),
    f"{R5}/logs/nc_DS01_no_s456.log": (1467, "a9a7ea2f3f8e55eea60f320d334aea7994f89ac266dee5d1ad76427eb2ae81fa"),
    f"{R5}/logs/nc_DS01_no_s789.log": (1465, "2d8df45624333d18f5b3b3e0ae6bdff3003059824bba328a245da707ef821cf2"),
    f"{R6}/logs/nc_DS03_full_s123.log": (1486, "81d535acc0f5f5330aaa7a844b020b7173e4719565570135faa54fb366718c6e"),
    f"{R6}/logs/nc_DS03_full_s456.log": (1485, "cc01fcda2251b8abb5d92fec982474f19351356c8e96ea9c871685155703192f"),
}
IN_TRAINING = [f"{R6}/logs/nc_DS03_full_s2024.log", f"{R6}/logs/nc_DS03_full_s789.log",
               f"{R6}/logs/nc_DS03_no_s123.log", f"{R6}/logs/nc_DS03_no_s789.log"]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def corruption_scan(lp):
    b = open(lp, "rb").read()
    out = {"bytes": len(b), "utf8_strict_ok": True, "errors": [], "head_repr": repr(b[:160])}
    try:
        txt = b.decode("utf-8")
        out["chars"] = len(txt)
        out["official_check_present"] = "official_check" in txt
    except UnicodeDecodeError as e:
        out["utf8_strict_ok"] = False
        out["errors"].append({"start": e.start, "end": e.end, "reason": e.reason,
                              "context_repr": repr(b[max(0, e.start-40):e.end+40])})
        txt = b.decode("utf-8", "replace")
        out["chars_replaced"] = txt.count("\ufffd")
        out["official_check_present"] = "official_check" in txt
    return out

def main():
    rep = {"task": "t30 DS03失败三件+日志损坏标注+缓存核查", "started": time.strftime("%F %T"),
           "files": {}, "corruption": {}, "staleness": {}, "issues": []}
    c = client(); sftp = c.open_sftp()
    def fetch_verify(rel, esize, esha, strict=True):
        rp = f"{RBASE}/{rel}"; lp = os.path.join(MIRROR, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        rsz = sftp.stat(rp).st_size
        if os.path.exists(lp) and os.path.getsize(lp) == rsz and sha256(lp) == esha:
            act = "already_ok"
        else:
            sftp.get(rp, lp); act = "downloaded"
        lsz = os.path.getsize(lp); lsha = sha256(lp)
        ok = (lsz == rsz) and (lsha == esha) and (esize is None or lsz == esize) and lsz > 0
        rep["files"][rel] = {"size": lsz, "sha256": lsha, "ok": ok, "action": act}
        print(("OK " if ok else "FAIL ") + rel + f" ({lsz} B, {act})", flush=True)
        if not ok: rep["issues"].append(rel + " 校验失败")
        return lp, ok
    # ① 三件
    for rel, (sz, sh) in TRIO.items():
        fetch_verify(rel, sz, sh)
    fj = json.load(open(os.path.join(MIRROR, R6, "per_seed", "nc_DS03_no_s456.FAILED.json"), encoding="utf-8"))
    rep["failed_content"] = {"diverged_epoch": fj.get("diverged_epoch"), "final_loss": str(fj.get("final_loss")),
                             "status": fj.get("status"), "converged": fj.get("converged")}
    oj = json.load(open(os.path.join(MIRROR, R6, "per_seed", "nc_DS03_no_s456.outer_exit.json"), encoding="utf-8"))
    rep["outer_exit"] = oj
    if fj.get("diverged_epoch") != 65: rep["issues"].append(f"FAILED diverged_epoch={fj.get('diverged_epoch')}!=65")
    # ② 终态日志：哈希核对 + 损坏扫描（原件保留不拼造）
    for rel, (sz, sh) in TERMINAL_LOGS.items():
        lp, ok = fetch_verify(rel, sz, sh)
        if ok:
            rep["corruption"][rel] = corruption_scan(lp)
    lp = os.path.join(MIRROR, R6, "logs", "nc_DS03_no_s456.log")
    rep["corruption"][f"{R6}/logs/nc_DS03_no_s456.log"] = corruption_scan(lp)
    # ③ 在训日志过期核查：本地sha vs 服务器当前sha；过期重取（快照）
    for rel in IN_TRAINING:
        rp = f"{RBASE}/{rel}"; lp = os.path.join(MIRROR, rel.replace("/", os.sep))
        _, out, err = c.exec_command(f"sha256sum '{rp}'", timeout=60)
        srv_sha = out.read().decode().split()[0]
        rsz = sftp.stat(rp).st_size
        local_sha = sha256(lp) if os.path.exists(lp) else None
        stale = (local_sha != srv_sha)
        rec = {"server_sha256": srv_sha, "server_size": rsz, "local_sha256_before": local_sha, "stale": stale}
        if stale:
            sftp.get(rp, lp)
            rec["local_sha256_after"] = sha256(lp)
            rec["refetched"] = True
            rec["snapshot_note"] = "在训日志快照，训练继续更新；终态后由归档进程按大小/sha重取"
            if rec["local_sha256_after"] != srv_sha:
                rec["grew_during_fetch"] = True  # 取回期间增长，快照仍有效（内容为取回时服务器状态子集）
        else:
            rec["refetched"] = False
        rep["staleness"][rel] = rec
        print(("STALE->REFETCH " if stale else "FRESH ") + rel, flush=True)
    sftp.close(); c.close()
    # ④ roll_archive 失败分支覆盖核查
    ra = open(os.path.join(MIRROR, "_server_code", "roll_archive.py"), encoding="utf-8").read()
    import re
    mfail = re.search(r'if failed:\s*\n\s*files = \[(.*?)\]', ra)
    rep["roll_archive_failure_branch"] = {
        "files_expr": mfail.group(1).strip() if mfail else "NOT_FOUND",
        "covers_log": bool(mfail and ".log" in mfail.group(1)),
        "covers_outer_exit": bool(mfail and "outer_exit" in mfail.group(1)),
        "note": "现失败分支仅FAILED.json；captain待修加log+outer_exit（t30已手动补齐DS03_no_s456三件）"}
    # ⑤ manifest supp_t30（不重置complete）
    m = json.load(open(MANIFEST, encoding="utf-8"))
    stamped = []
    key = f"{R6}/nc_DS03_no_s456"
    if key in m:
        m[key].setdefault("supp_t30", {}).update({
            "failure_trio_archived": True, "trio_sha256": {os.path.basename(k): v[1] for k, v in TRIO.items()},
            "log_corruption": rep["corruption"][f"{R6}/logs/nc_DS03_no_s456.log"],
            "at": time.strftime("%F %T")})
        stamped.append(key)
    for rel, info in rep["corruption"].items():
        if rel == f"{R6}/logs/nc_DS03_no_s456.log": continue
        grp = rel.split("/")[0]; tag = os.path.basename(rel)[:-4]
        k = f"{grp}/{tag}"
        if k in m and not info["utf8_strict_ok"]:
            m[k].setdefault("supp_t30", {})["log_corruption"] = {
                "utf8_strict_ok": False, "errors": info["errors"], "chars_replaced": info.get("chars_replaced"),
                "note": "日志双写致开头official_check被外层exit覆盖部分UTF8断裂；原件保留不拼造", "at": time.strftime("%F %T")}
            stamped.append(k)
    json.dump(m, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rep["manifest_stamped"] = stamped
    n_corrupt = sum(1 for v in rep["corruption"].values() if not v["utf8_strict_ok"])
    rep["summary"] = {"trio_ok": all(rep["files"][k]["ok"] for k in TRIO),
                      "terminal_logs_ok": all(rep["files"][k]["ok"] for k in TERMINAL_LOGS),
                      "corrupted_logs": n_corrupt, "stale_refetched": sum(1 for v in rep["staleness"].values() if v["refetched"])}
    rep["all_ok"] = not rep["issues"] and rep["summary"]["trio_ok"] and rep["summary"]["terminal_logs_ok"]
    rep["finished"] = time.strftime("%F %T")
    json.dump(rep, open(os.path.join(HERE, "t30_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("summary:", rep["summary"])
    print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
    return 0 if rep["all_ok"] else 1

if __name__ == "__main__":
    sys.exit(main())