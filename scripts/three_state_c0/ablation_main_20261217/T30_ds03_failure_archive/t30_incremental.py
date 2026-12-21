# -*- coding: utf-8 -*-
"""t30 增量（Codex 07:33②）：18份终态日志双类别独立标注。
【首行覆盖】exit插入首行（official_check被截断）与【编码断裂】(invalid continuation byte)分别标。
终态增量校验：新终态日志随round6产出增量取回+扫描；原件保留不拼造；manifest supp_t30更新不重置complete。
不触碰PID90281（旧版待自然加载）；不清理；低CPU/IO。
"""
import os, sys, json, hashlib, time, re
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

RBASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
MANIFEST = os.path.join(MIRROR, "_roll_archive_manifest.json")
R5 = "T21_noncross_round5_DS01"; R6 = "T21_noncross_round6_N1"
EXIT_RE = re.compile(rb"exit=-?\d+\s+\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

def discover(c):
    """按实际完成清单动态发现终态/在训日志（每轮归档后增量检查机制，避免重复漏标）。
    终态 = per_seed 主tag(.json/.FAILED.json，排除.p1a_eval/.outer_exit派生)；在训 = 有log无终态per_seed。"""
    terminal, in_training = [], []
    for grp in (R5, R6):
        _, out, _ = c.exec_command(f"ls {RBASE}/{grp}/per_seed/ 2>/dev/null; "
                                   f"echo ===; ls {RBASE}/{grp}/logs/ 2>/dev/null", timeout=60)
        txt = out.read().decode()
        ps_part, log_part = txt.split("===", 1)
        tags = set()
        for fn in ps_part.split():
            if fn.endswith(".FAILED.json"):
                tags.add(fn[:-len(".FAILED.json")])
            elif fn.endswith(".json") and ".p1a_eval" not in fn and ".outer_exit" not in fn:
                tags.add(fn[:-len(".json")])
        logs = [fn for fn in log_part.split() if fn.startswith("nc_") and fn.endswith(".log")]
        for tag in sorted(tags):
            if f"{tag}.log" in logs:
                terminal.append(f"{grp}/logs/{tag}.log")
        for fn in sorted(logs):
            if fn[:-4] not in tags:
                in_training.append(f"{grp}/logs/{fn}")
    return terminal, in_training

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def scan(lp):
    b = open(lp, "rb").read()
    line1 = b.split(b"\n")[0]
    out = {"bytes": len(b)}
    # 类别1：编码断裂（UTF8严格解码）
    try:
        b.decode("utf-8")
        out["encoding_break"] = False
    except UnicodeDecodeError as e:
        out["encoding_break"] = True
        out["encoding_errors"] = [{"start": e.start, "end": e.end, "reason": e.reason,
                                   "context_repr": repr(b[max(0, e.start-40):e.end+40])}]
        out["replacement_chars"] = b.decode("utf-8", "replace").count("\ufffd")
    # 类别2：首行覆盖（exit插入首行，official_check截断）
    m = EXIT_RE.search(line1)
    starts_oc = line1.startswith(b"labels v2 official_check")
    # official_check首行是否完整：reason字符串应闭合且dict闭合（正常首行以 } 结束或含完整引号对）
    truncated = starts_oc and (b"}" not in line1 or line1.count(b"'") % 2 == 1)
    out["first_line_overwrite"] = bool(m and starts_oc)
    out["official_check_truncated"] = bool(truncated)
    out["exit_insertion"] = m.group(0).decode() if m else None
    out["line1_repr"] = repr(line1[:240])
    return out

def main():
    rep = {"task": "t30增量 双类别标注", "started": time.strftime("%F %T"), "logs": {}, "staleness": {}, "issues": []}
    c = client(); sftp = c.open_sftp()
    TERMINAL, IN_TRAINING = discover(c)
    rep["discovered"] = {"terminal_n": len(TERMINAL), "in_training_n": len(IN_TRAINING),
                         "terminal": TERMINAL, "in_training": IN_TRAINING}
    print(f"discovered: terminal={len(TERMINAL)} in_training={len(IN_TRAINING)}", flush=True)
    # 服务器当前SHA（终态稳定）
    files = TERMINAL + IN_TRAINING
    cmd = "cd " + RBASE + " && sha256sum " + " ".join("'" + f + "'" for f in files)
    _, out, err = c.exec_command(cmd, timeout=120)
    srv = {}
    for line in out.read().decode().splitlines():
        parts = line.split()
        if len(parts) == 2: srv[parts[1]] = parts[0]
    for rel in TERMINAL:
        if rel not in srv: rep["issues"].append(rel + " 服务器缺失"); continue
        rp = f"{RBASE}/{rel}"; lp = os.path.join(MIRROR, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        esha = srv[rel]; rsz = sftp.stat(rp).st_size
        before = sha256(lp) if os.path.exists(lp) else None
        if before == esha and os.path.getsize(lp) == rsz:
            act = "already_current"
        else:
            sftp.get(rp, lp); act = "incremental_fetch"
        lsha = sha256(lp); lsz = os.path.getsize(lp)
        ok = (lsha == esha and lsz == rsz and lsz > 0)
        info = scan(lp)
        info.update({"sha256": lsha, "size": lsz, "verify_ok": ok, "action": act, "local_sha_before": before})
        rep["logs"][rel] = info
        if not ok: rep["issues"].append(rel + " 校验失败")
        print(("OK " if ok else "FAIL ") + rel.split("/")[-1] +
              f" 首行覆盖={info['first_line_overwrite']} 编码断裂={info['encoding_break']} ({act})", flush=True)
    # 在训日志快照过期核查
    for rel in IN_TRAINING:
        if rel not in srv: continue
        rp = f"{RBASE}/{rel}"; lp = os.path.join(MIRROR, rel.replace("/", os.sep))
        esha = srv[rel]; rsz = sftp.stat(rp).st_size
        before = sha256(lp) if os.path.exists(lp) else None
        stale = before != esha
        rec = {"server_sha256": esha, "server_size": rsz, "local_sha_before": before, "stale": stale}
        if stale:
            os.makedirs(os.path.dirname(lp), exist_ok=True)
            sftp.get(rp, lp)
            rec["local_sha_after"] = sha256(lp); rec["refetched"] = True
            rec["snapshot_note"] = "在训快照，终态后归档重取"
        else:
            rec["refetched"] = False
        rep["staleness"][rel] = rec
        print(("STALE->REFETCH " if stale else "FRESH ") + rel.split("/")[-1], flush=True)
    sftp.close(); c.close()
    # manifest supp_t30 双类别标注（不重置complete；保留已有supp字段）
    m = json.load(open(MANIFEST, encoding="utf-8"))
    stamped, missing_entries = [], []
    for rel, info in rep["logs"].items():
        grp = rel.split("/")[0]; tag = os.path.basename(rel)[:-4]
        key = f"{grp}/{tag}"
        if key not in m:
            missing_entries.append(key); continue
        supp = m[key].setdefault("supp_t30", {})
        lc = supp.get("log_corruption", {})
        lc.update({"first_line_overwrite": info["first_line_overwrite"],
                   "official_check_truncated": info["official_check_truncated"],
                   "exit_insertion": info["exit_insertion"],
                   "encoding_break": info["encoding_break"],
                   "encoding_errors": info.get("encoding_errors", []),
                   "replacement_chars": info.get("replacement_chars", 0),
                   "line1_repr": info["line1_repr"],
                   "note": "首行覆盖与编码断裂独立标注；原件保留不拼造",
                   "incremental_at": time.strftime("%F %T")})
        supp["log_corruption"] = lc
        stamped.append(key)
    json.dump(m, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rep["manifest_stamped"] = stamped
    rep["manifest_missing_entries"] = missing_entries
    n_first = sum(1 for v in rep["logs"].values() if v["first_line_overwrite"])
    n_break = sum(1 for v in rep["logs"].values() if v["encoding_break"])
    rep["summary"] = {"terminal_logs": len(rep["logs"]), "first_line_overwrite": n_first,
                      "encoding_break": n_break,
                      "break_list": [k.split("/")[-1] for k, v in rep["logs"].items() if v["encoding_break"]],
                      "stale_refetched": sum(1 for v in rep["staleness"].values() if v["refetched"])}
    rep["all_ok"] = not rep["issues"] and len(rep["logs"]) == len(TERMINAL)
    rep["finished"] = time.strftime("%F %T")
    json.dump(rep, open(os.path.join(HERE, "t30_incremental_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("summary:", json.dumps(rep["summary"], ensure_ascii=False))
    print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
    return 0 if rep["all_ok"] else 1

if __name__ == "__main__":
    sys.exit(main())
