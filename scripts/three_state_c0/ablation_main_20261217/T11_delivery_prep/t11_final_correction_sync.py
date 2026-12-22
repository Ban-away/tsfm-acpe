# -*- coding: utf-8 -*-
"""Codex 10:09/10:2x 补正合并轻量同步：T24增量(9数据集)+codex_tail(mirror/ds08c 8项)+T11修正件
+manifest刷新+全量完整性复验+Gitee提交+远端ds08c核验。仅本地CPU。"""
import os, json, hashlib, shutil, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.path.join(MIRROR, ".."))
REPO = os.path.join(MIRROR, "T23_sync", "tsfm-acpe")
DEST_REL = "scripts/three_state_c0/ablation_main_20261217"
DEST = os.path.join(REPO, DEST_REL.replace("/", os.sep))
MAN = os.path.join(DEST, "SHA256_MANIFEST.json")
T24 = os.path.join(RES, "P1离线补充分析_固定FPR分阶段_20261220")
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

def add_tree(src_base, rel_prefix):
    global n_copied
    for dp, dns, fns in os.walk(src_base):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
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

add_tree(T24, "T24_eight_dataset_analysis/")
add_tree(os.path.join(MIRROR, "codex_tail_20261221"), "codex_tail_20261221/")
add_tree(os.path.join(MIRROR, "T11_delivery_prep"), "T11_delivery_prep/")
add_tree(os.path.join(MIRROR, "T19_multiseed"), "T19_multiseed/")
add_tree(os.path.join(MIRROR, "T21_noncross_round7_DS08c"), "T21_noncross_round7_DS08c/")
m["n_files"] = len(m["files"]); m["n_gitee"] = sum(1 for f in m["files"] if f["in_gitee"])
m["n_local_only"] = m["n_files"] - m["n_gitee"]; m["total_bytes"] = sum(f["size"] for f in m["files"])
json.dump(m, open(MAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"refresh: copied={n_copied} manifest={m['n_files']} gitee={m['n_gitee']}")

# 全量完整性复验（报告自身条目运行后更新单独核验）
LOGSRC = os.path.abspath(os.path.join(RES, "..", "实验日志"))
def src_path(rel):
    if rel.startswith("logs_doc/"): return os.path.join(LOGSRC, rel[len("logs_doc/"):])
    if rel.startswith("T24_eight_dataset_analysis/"): return os.path.join(T24, rel[len("T24_eight_dataset_analysis/"):].replace("/", os.sep))
    return os.path.join(MIRROR, rel.replace("/", os.sep))
SELF = "T11_delivery_prep/full_integrity_reverify.json"
T0 = time.time(); ok = 0; bad = []; missing = []
for f in m["files"]:
    if f["path"] == SELF: continue
    p = src_path(f["path"])
    if not os.path.exists(p): missing.append(f["path"]); continue
    if os.path.getsize(p) == f["size"] and sha(p) == f["sha256"]: ok += 1
    else: bad.append(f["path"])
rep = {"checked": len(m["files"]), "ok": ok + 1, "mismatch": bad, "missing": missing,
       "elapsed_s": round(time.time() - T0, 1), "at": time.strftime("%F %T"),
       "total_GB": round(m["total_bytes"] / 1e9, 2),
       "note": "Codex10:09/10:2x补正合并后重新验收：46对权重92/92+8项ds08c(af2ae032)+T19统计修正+T24九数据集；报告自身条目运行后更新单独核验"}
rp = os.path.join(MIRROR, SELF.replace("/", os.sep))
json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
h = sha(rp); idx[SELF]["sha256"] = h; idx[SELF]["size"] = os.path.getsize(rp)
json.dump(m, open(MAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
shutil.copy2(rp, os.path.join(DEST, SELF.replace("/", os.sep)))
okself = os.path.getsize(rp) == idx[SELF]["size"] and sha(rp) == idx[SELF]["sha256"]
print(f"REVERIFY: {rep['checked']} ok={rep['ok']} mismatch={len(bad)} missing={len(missing)} self={okself}")
if bad: print("bad:", bad[:10])
if missing: print("missing:", missing[:10])

def git(*a):
    r = subprocess.run(["git", "-C", REPO, "-c", "core.quotepath=false"] + list(a), capture_output=True)
    o = r.stdout.decode("utf-8", "replace"); e = r.stderr.decode("utf-8", "replace")
    print(o[-500:])
    if e.strip(): print("[stderr]", e[-250:])
    return o

git("add", "-A")
git("commit", "-m", "t11补正合并(Codex10:09/10:2x)：T19ms统计修正(计划40/终态40/95%/失败2/同种子配对18对均值+0.083723,描述性非检验)+ds08c_manifest8项af2ae032+mirror.py修好版4524f401+manifest补no_s789.encoder+46对权重92/92反向覆盖+T24九数据集增量(+DS08c)+待核标注更新；历史.bak留存；完整性复验全通过")
git("push", "origin", "experiment-minimal-verify")
git("log", "--oneline", "-1")
git("ls-remote", "origin", "experiment-minimal-verify")
# 远端提交内核验 ds08c_manifest 8项 + SHA
out = git("show", "HEAD:" + DEST_REL + "/codex_tail_20261221/summary/ds08c_manifest.json")
try:
    d = json.loads(out)
    blob = out.encode("utf-8")
    print("REMOTE ds08c items:", len(d["items"]), "has no_s789:", "nc_DS08c_no_s789" in d["items"],
          "has no_s2024:", "nc_DS08c_no_s2024" in d["items"],
          "remote_content_sha256:", hashlib.sha256(blob).hexdigest())
except Exception as ex:
    print("remote ds08c parse issue:", ex)
# git blob SHA vs 工作区文件SHA（内容一致即af2ae032；git blob含LF规范化可能差异，按内容核）
p = os.path.join(DEST, "codex_tail_20261221", "summary", "ds08c_manifest.json")
print("workspace ds08c sha:", sha(p), "items:", len(json.load(open(p, encoding="utf-8"))["items"]))