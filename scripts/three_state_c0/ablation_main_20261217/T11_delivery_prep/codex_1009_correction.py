# -*- coding: utf-8 -*-
"""Codex 10:09 归档补正（本地，禁发车/重跑/关机/改论文）：
①SHA256_MANIFEST补nc_DS08c_no_s789.encoder.pt + 46对权重(92件)反向覆盖核验 + 生成器根因
②ds08c_manifest以first42_expected.json刷新至8项(旧版.bak) + events/诊断摘要核对 + mirror.py结束条件修正(本地副本,.bak)
③t11最终状态/待核标注更新(旧版.bak)
"""
import os, json, hashlib, shutil, time
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
DEST = os.path.join(MIRROR, "T23_sync", "tsfm-acpe", "scripts", "three_state_c0", "ablation_main_20261217")
MAN = os.path.join(DEST, "SHA256_MANIFEST.json")
CT = os.path.join(MIRROR, "codex_tail_20261221")
R7 = os.path.join(MIRROR, "T21_noncross_round7_DS08c")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

rep = {"task": "Codex10:09归档补正", "at": time.strftime("%F %T"), "issues": []}
m = json.load(open(MAN, encoding="utf-8"))
idx = {f["path"]: f for f in m["files"]}

# ① 补漏列权重
rel = "T21_noncross_round7_DS08c/checkpoints/nc_DS08c_no_s789.encoder.pt"
p = os.path.join(MIRROR, rel.replace("/", os.sep))
EXPECT = ("4e7ea0a4bbd6a11d5b07b58f39ecf42e26f40bec9da012dab6ecbe6921837cd7", 477991067)
h = sha(p); sz = os.path.getsize(p)
assert (h, sz) == EXPECT, (h, sz)
if rel not in idx:
    e = {"path": rel, "size": sz, "sha256": h, "in_gitee": False,
         "storage": "local_only(大权重仅清单)", "note": "Codex10:09补列：轻量同步mtime新鲜度守卫跳过所致，非roll_archive遗漏"}
    m["files"].append(e); idx[rel] = e
    rep["missing_entry_added"] = rel
else:
    idx[rel]["sha256"] = h; idx[rel]["size"] = sz
    rep["missing_entry_added"] = "already_present_refreshed"

# 46对权重反向覆盖（T19ms38 + round7 8）
t19ev = json.load(open(os.path.join(HERE, "t19_multiseed_urgent_evidence.json"), encoding="utf-8"))
r7ev = json.load(open(os.path.join(HERE, "codex_tail_archive_evidence.json"), encoding="utf-8"))
pairs = []
for f in sorted(os.listdir(os.path.join(MIRROR, "T19_multiseed", "checkpoints"))):
    if f.endswith(".encoder.pt"):
        pairs.append(("T19_multiseed", f[:-len(".encoder.pt")], t19ev["files"]))
for f in sorted(os.listdir(os.path.join(R7, "checkpoints"))):
    if f.endswith(".encoder.pt"):
        pairs.append(("T21_noncross_round7_DS08c", f[:-len(".encoder.pt")], r7ev["files"]))
cov = {"pairs": len(pairs), "ok": 0, "bad": []}
for grp, tag, ev in pairs:
    for suffix in (".encoder.pt", ".head.pt"):
        rel2 = f"{grp}/checkpoints/{tag}{suffix}"
        lp = os.path.join(MIRROR, rel2.replace("/", os.sep))
        evkey = rel2 if grp == "T21_noncross_round7_DS08c" else rel2[len("T19_multiseed/"):]
        srv = ev.get(evkey, {}).get("sha256")
        inman = rel2 in idx
        lok = os.path.exists(lp) and sha(lp) == srv if srv else False
        man_ok = inman and idx[rel2]["sha256"] == srv
        if lok and man_ok:
            cov["ok"] += 1
        else:
            cov["bad"].append({"rel": rel2, "local_match": lok, "in_manifest": inman, "manifest_match": man_ok})
rep["weight_reverse_coverage"] = cov
if cov["bad"]: rep["issues"].append("权重反向覆盖缺口: " + str(cov["bad"][:5]))

# ② ds08c_manifest 刷新至8项
auth = json.load(open(os.path.join(R7, "first42_expected.json"), encoding="utf-8"))
assert len(auth["items"]) == 8, len(auth["items"])
old = os.path.join(CT, "summary", "ds08c_manifest.json")
shutil.copy2(old, old + ".bak_6items_" + time.strftime("%Y%m%d_%H%M%S"))
shutil.copy2(os.path.join(R7, "first42_expected.json"), old)
# Gitee 镜像同步
gdst = os.path.join(DEST, "codex_tail_20261221", "summary", "ds08c_manifest.json")
shutil.copy2(old, gdst)
new = json.load(open(old, encoding="utf-8"))
rep["ds08c_manifest_items"] = len(new["items"])
# 与per_seed核对composite5/status
psdir = os.path.join(R7, "per_seed")
xcheck = {}
for tag, it in new["items"].items():
    pj = os.path.join(psdir, tag + ".json")
    j = json.load(open(pj, encoding="utf-8"))
    pe = j.get("p1a_eval") or {}
    c5 = pe.get("composite5", j.get("composite5"))
    xcheck[tag] = {"manifest_c5": it.get("composite5"), "per_seed_c5": c5,
                   "match": abs((it.get("composite5") or 0) - (c5 or 0)) < 1e-9,
                   "status": it.get("status"), "converged": j.get("converged")}
    if not xcheck[tag]["match"]: rep["issues"].append(tag + " composite5不一致")
rep["ds08c_per_seed_xcheck"] = xcheck
# events + 诊断摘要核对
evs = [json.loads(l) for l in open(os.path.join(CT, "events.jsonl"), encoding="utf-8").read().splitlines() if l.strip().endswith("}")]
r7_success = sorted({e["tag"] for e in evs if e.get("status") == "success" and e["tag"].startswith("nc_DS08c")})
rep["events_round7_success"] = r7_success
rep["dispatch_complete"] = any(e.get("tag") == "dispatch" and e.get("status") == "complete" for e in evs)
rep["diag_outcomes"] = {
    "trace42": json.load(open(os.path.join(CT, "trace42", "outcome.json"), encoding="utf-8")),
    "replay123": json.load(open(os.path.join(CT, "replay123", "outcome.json"), encoding="utf-8"))}

# mirror.py 结束条件修正（本地副本）
mp = os.path.join(CT, "mirror.py")
shutil.copy2(mp, mp + ".bak_diagonly_" + time.strftime("%Y%m%d_%H%M%S"))
mt = open(mp, encoding="utf-8").read()
old_cond = "    events=[json.loads(line) for line in (Q/'events.jsonl').read_text().splitlines() if line.endswith('}')]\n    return len({e['tag'] for e in events if e['status']=='diagnostic_exit'})==2"
new_cond = """    events=[json.loads(line) for line in (Q/'events.jsonl').read_text().splitlines() if line.endswith('}')]
    diag_done=len({e['tag'] for e in events if e['status']=='diagnostic_exit'})==2
    # Codex10:09修正：须正式队列全终态(dispatch complete事件，含48项success/diverged)+诊断完成，
    # 而非仅两诊断退出（旧条件致ds08c_manifest停在6项缺no_s789/no_s2024）
    dispatch_done=any(e.get('tag')=='dispatch' and e.get('status')=='complete' for e in events)
    return diag_done and dispatch_done"""
assert old_cond in mt, "mirror.py条件行未匹配"
mt = mt.replace(old_cond, new_cond)
old_loop = "            try:\n                if sync():break\n            except Exception: traceback.print_exc()"
new_loop = "            try:\n                done=sync()\n                if done:\n                    sync();break  # 终态后再同步一次确保末批产物入镜像\n            except Exception: traceback.print_exc()"
assert old_loop in mt, "mirror.py循环行未匹配"
mt = mt.replace(old_loop, new_loop)
open(mp, "w", encoding="utf-8", newline="").write(mt)
rep["mirror_py_fixed"] = True

# 生成器根因修正：t11_lightweight_gitee.py mtime守卫记录跳过件
gp = os.path.join(HERE, "t11_lightweight_gitee.py")
gt = open(gp, encoding="utf-8").read()
old_guard = '            if fn.endswith((".pt", ".npz")) and (time.time() - os.path.getmtime(p)) < 180:\n                continue  # 在写的大文件暂缓入清单，待完成后下轮收录'
new_guard = '            if fn.endswith((".pt", ".npz")) and (time.time() - os.path.getmtime(p)) < 180:\n                SKIPPED_FRESH.append(rel_prefix + os.path.relpath(p, src_base).replace(os.sep, "/"))\n                continue  # 在写的大文件暂缓入清单；跳过件记录于SKIPPED_FRESH，须后续pass补录（Codex10:09根因）'
if old_guard in gt:
    gt = gt.replace(old_guard, new_guard)
    gt = gt.replace("n_copied = 0\n", "n_copied = 0\nSKIPPED_FRESH = []\n", 1)
    gt = gt.replace('print(f"copied/updated={n_copied} manifest={m[\'n_files\']} gitee={m[\'n_gitee\']}")',
                    'print(f"copied/updated={n_copied} manifest={m[\'n_files\']} gitee={m[\'n_gitee\']} skipped_fresh={SKIPPED_FRESH}")')
    open(gp, "w", encoding="utf-8", newline="").write(gt)
    rep["generator_guard_fixed"] = True
rep["root_cause"] = ("SHA256_MANIFEST漏列根因=t11_lightweight_gitee.py的.pt/.npz mtime<180s新鲜度守卫在最终同步时跳过仍在归档写入的no_s789.encoder.pt且无后续补录pass；"
                     "roll_archive.py v29 GROUPS含round7且权重取回+md5校验逻辑正常（本地件SHA与服务器一致、ckpt_archived标记在案），非其遗漏。"
                     "ds08c_manifest 6项根因=mirror.py仅以两诊断diagnostic_exit为结束条件，早于dispatch complete(09:03:20)退出，未及同步8项终版first42_expected.json。")

m["n_files"] = len(m["files"])
m["n_gitee"] = sum(1 for f in m["files"] if f["in_gitee"])
m["n_local_only"] = m["n_files"] - m["n_gitee"]
m["total_bytes"] = sum(f["size"] for f in m["files"])
json.dump(m, open(MAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
rep["all_ok"] = not rep["issues"]
json.dump(rep, open(os.path.join(HERE, "codex_1009_correction_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("pairs:", cov["pairs"], "files_ok:", cov["ok"], "/92 bad:", len(cov["bad"]))
print("ds08c items:", rep["ds08c_manifest_items"], "events r7 success:", len(r7_success), "dispatch_complete:", rep["dispatch_complete"])
print("diag:", rep["diag_outcomes"])
print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))