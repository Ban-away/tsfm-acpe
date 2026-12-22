# -*- coding: utf-8 -*-
"""t11 轻量Gitee同步（Codex接管轮）：codex_tail干净文本+新脚本+隔离留证+round7+T33+T19ms当前文本+追加汇总。
大权重/npz不入Gitee仅清单；绝不把模拟事件计为真实执行（隔离留证除外，明确标注）。"""
import os, sys, json, hashlib, shutil, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.path.join(MIRROR, ".."))
REPO = os.path.join(MIRROR, "T23_sync", "tsfm-acpe")
DEST_REL = "scripts/three_state_c0/ablation_main_20261217"
DEST = os.path.join(REPO, DEST_REL.replace("/", os.sep))
MAN = os.path.join(DEST, "SHA256_MANIFEST.json")
SKIP_EXT = {".npz", ".pt", ".h5", ".parquet", ".pyc"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def skip(fn):
    return (os.path.splitext(fn)[1].lower() in SKIP_EXT or fn == "roll_archive.py"
            or (fn.startswith("patch_") and fn.endswith(".py")) or fn.endswith(".t23part"))

m = json.load(open(MAN, encoding="utf-8"))
idx = {f["path"]: f for f in m["files"]}
n_copied = 0
SKIPPED_FRESH = []

def add_tree(src_base, rel_prefix):
    global n_copied
    for dp, dns, fns in os.walk(src_base):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            if fn.endswith((".pt", ".npz")) and (time.time() - os.path.getmtime(p)) < 180:
                SKIPPED_FRESH.append(rel_prefix + os.path.relpath(p, src_base).replace(os.sep, "/"))
                continue  # 在写的大文件暂缓入清单；跳过件记录于SKIPPED_FRESH，须后续pass补录（Codex10:09根因）
            rel = rel_prefix + os.path.relpath(p, src_base).replace(os.sep, "/")
            sz = os.path.getsize(p); h = sha(p)
            e = idx.get(rel)
            if e is None:
                e = {"path": rel, "size": sz, "sha256": h, "in_gitee": not skip(fn),
                     "storage": "gitee+local" if not skip(fn) else "local_only(gitignore)"}
                m["files"].append(e); idx[rel] = e
            else:
                e["size"] = sz; e["sha256"] = h
            if not skip(fn):
                dst = os.path.join(DEST, rel.replace("/", os.sep))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst) or os.path.getsize(dst) != sz or sha(dst) != h:
                    shutil.copy2(p, dst); n_copied += 1

add_tree(os.path.join(MIRROR, "codex_tail_20261221"), "codex_tail_20261221/")
add_tree(os.path.join(MIRROR, "T21_noncross_round7_DS08c"), "T21_noncross_round7_DS08c/")
add_tree(os.path.join(MIRROR, "T19_multiseed"), "T19_multiseed/")
t33 = os.path.join(RES, "P1离线补充分析_固定FPR分阶段_20261220", "T33_MUSE留负荷")
add_tree(t33, "T24_eight_dataset_analysis/T33_MUSE留负荷/")
for fn in ("t11_addendum_20261221_night.md", "codex_tail_archive_evidence.json",
           "t19_multiseed_first_batch_evidence.json", "t19_multiseed_urgent_evidence.json",
           "full_integrity_reverify.json"):
    p = os.path.join(HERE, fn)
    if os.path.exists(p):
        rel = "T11_delivery_prep/" + fn
        sz = os.path.getsize(p); h = sha(p)
        e = idx.get(rel)
        if e is None:
            e = {"path": rel, "size": sz, "sha256": h, "in_gitee": True, "storage": "gitee+local"}
            m["files"].append(e); idx[rel] = e
        else:
            e["size"] = sz; e["sha256"] = h
        dst = os.path.join(DEST, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst) or sha(dst) != h:
            shutil.copy2(p, dst); n_copied += 1

m["n_files"] = len(m["files"])
m["n_gitee"] = sum(1 for f in m["files"] if f["in_gitee"])
m["n_local_only"] = m["n_files"] - m["n_gitee"]
m["total_bytes"] = sum(f["size"] for f in m["files"])
m["sim_isolation_note"] = "isolated_scheduler_tests为模拟测试留证（PID99999/tmp9f1n9adj），不计真实执行；正式events.jsonl 12行干净无模拟标记"
json.dump(m, open(MAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"copied/updated={n_copied} manifest={m['n_files']} gitee={m['n_gitee']} skipped_fresh={SKIPPED_FRESH}")

def git(*a):
    r = subprocess.run(["git", "-C", REPO, "-c", "core.quotepath=false"] + list(a), capture_output=True)
    print(r.stdout.decode("utf-8", "replace")[-400:])
    if r.stderr: print("[stderr]", r.stderr.decode("utf-8", "replace")[-250:])
    return r.returncode

git("add", "-A")
git("commit", "-m", "t11轻量同步(Codex接管轮)：codex_tail新总控watch_v2/dispatch_v2+干净events12行+dispatch_v2.json心跳48项+隔离留证(模拟不计真实执行)+接续与审核说明+round7放行件+T33原表留负荷分析(CF1.0/TE0.857/CFTF0.786/CFTE0.75,非模型推理)+T19_multiseed当前文本+追加汇总；大权重仅清单勿删")
git("push", "origin", "experiment-minimal-verify")
git("log", "--oneline", "-1")
git("ls-remote", "origin", "experiment-minimal-verify")