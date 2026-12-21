# -*- coding: utf-8 -*-
"""t11 整合③：归档完整性 + Gitee 同步（tsfm-acpe experiment-minimal-verify）。
- 全量文本件（结果/配置/日志/脚本/清单/日志文档/T24包/统计准备件/归档证据）→ scripts/three_state_c0/ablation_main_20261217/
- 排除：_archive_cleanup_20261217、patch_*.py、roll_archive.py(captain管控)、*.pt/*.npz(原仓库gitignore，大权重仅SHA256_MANIFEST)
- SHA256_MANIFEST 全量重建（本地归档逐件sha256，含大权重路径+哈希）
用法: python t11_gitee_sync.py prepare|commit
"""
import os, sys, json, shutil, hashlib, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.path.join(MIRROR, ".."))
REPO = os.path.join(MIRROR, "T23_sync", "tsfm-acpe")
DEST_REL = "scripts/three_state_c0/ablation_main_20261217"
DEST = os.path.join(REPO, DEST_REL.replace("/", os.sep))
LOGSRC = os.path.abspath(os.path.join(RES, "..", "实验日志"))
T24SRC = os.path.join(RES, "P1离线补充分析_固定FPR分阶段_20261220")
GROUPS = ["G1_film_branch", "G2_strict_vae", "G3_norm_identity", "G4_mod_position",
          "G5_cross_dataset", "G6_unseen_conditions", "P1A_strict", "P1B_entry", "P1C_event_online",
          "T16_matched", "T17_loo", "T18_pointwise", "T19_AGTF30", "T19_smoke_ds", "T19_unit_holdout",
          "T20_MUSE", "T21_N1", "T21_noncross_round1", "T21_noncross_round2", "T21_noncross_round3_DS02",
          "T21_noncross_round4_N1", "T21_noncross_round5_DS01", "T21_noncross_round6_N1",
          "T22_transfer", "T22_verify_rng", "T22_verify_rng2", "DS04_456_diag", "G4_repr_diag"]
WORKDIRS = ["T10_stats_recompute", "T11_delivery_prep", "T28_ds01_recovery", "T29_archive_backfill", "T30_ds03_failure_archive"]
SKIP_EXT = {".npz", ".pt", ".h5", ".parquet", ".pyc"}

def skip_file(fn):
    if fn == "roll_archive.py": return True
    if fn.startswith("patch_") and fn.endswith(".py"): return True
    if fn.endswith(".t23part"): return True
    if fn == ".manifest.lock": return True
    return os.path.splitext(fn)[1].lower() in SKIP_EXT

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def copy_if_changed(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src) and sha256(dst) == sha256(src):
        return False
    shutil.copy2(src, dst)
    return True

def prepare():
    n_copied = 0; manifest = []
    def walk_collect(base, rel_prefix, gitee=True):
        nonlocal n_copied
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in ("__pycache__", ".git")]
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                rel = rel_prefix + os.path.relpath(p, base).replace(os.sep, "/")
                sz = os.path.getsize(p); h = sha256(p)
                in_gitee = gitee and not skip_file(fn)
                manifest.append({"path": rel, "size": sz, "sha256": h, "in_gitee": in_gitee,
                                 "storage": "gitee+local" if in_gitee else "local_only(gitignore/管控排除)"})
                if in_gitee:
                    if copy_if_changed(p, os.path.join(DEST, rel.replace("/", os.sep))):
                        n_copied += 1
    for g in GROUPS:
        b = os.path.join(MIRROR, g)
        if os.path.isdir(b): walk_collect(b, g + "/")
    for w in WORKDIRS:
        b = os.path.join(MIRROR, w)
        if os.path.isdir(b): walk_collect(b, w + "/")
    # root files
    for fn in sorted(os.listdir(MIRROR)):
        p = os.path.join(MIRROR, fn)
        if os.path.isfile(p):
            sz = os.path.getsize(p); h = sha256(p)
            in_gitee = not skip_file(fn)
            manifest.append({"path": fn, "size": sz, "sha256": h, "in_gitee": in_gitee,
                             "storage": "gitee+local" if in_gitee else "local_only"})
            if in_gitee and copy_if_changed(p, os.path.join(DEST, fn)):
                n_copied += 1
    # scripts → code/_server_code
    sc = os.path.join(MIRROR, "_server_code")
    for dp, dns, fns in os.walk(sc):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            rel = "_server_code/" + os.path.relpath(p, sc).replace(os.sep, "/")
            sz = os.path.getsize(p); h = sha256(p)
            in_gitee = not skip_file(fn)
            manifest.append({"path": rel, "size": sz, "sha256": h, "in_gitee": in_gitee,
                             "storage": "gitee+local" if in_gitee else "local_only(管控/patch排除)"})
            if in_gitee and copy_if_changed(p, os.path.join(DEST, "code", rel.replace("/", os.sep))):
                n_copied += 1
    # logs_doc ← 实验日志
    if os.path.isdir(LOGSRC):
        for fn in sorted(os.listdir(LOGSRC)):
            p = os.path.join(LOGSRC, fn)
            if os.path.isfile(p) and fn.endswith((".md", ".txt")):
                rel = "logs_doc/" + fn
                manifest.append({"path": rel, "size": os.path.getsize(p), "sha256": sha256(p),
                                 "in_gitee": True, "storage": "gitee+local"})
                if copy_if_changed(p, os.path.join(DEST, "logs_doc", fn)):
                    n_copied += 1
    # T24 包
    if os.path.isdir(T24SRC):
        for dp, dns, fns in os.walk(T24SRC):
            dns[:] = [d for d in dns if d != "__pycache__"]
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                rel = "T24_eight_dataset_analysis/" + os.path.relpath(p, T24SRC).replace(os.sep, "/")
                in_gitee = not skip_file(fn)
                manifest.append({"path": rel, "size": os.path.getsize(p), "sha256": sha256(p),
                                 "in_gitee": in_gitee, "storage": "gitee+local" if in_gitee else "local_only"})
                if in_gitee and copy_if_changed(p, os.path.join(DEST, rel.replace("/", os.sep))):
                    n_copied += 1
    big = [m for m in manifest if m["path"].endswith(".pt") and m["size"] > 50_000_000]
    man = {"generated_by": "t11_gitee_sync.py", "task": "t11整合交付 全量归档清单",
           "remote": "gitee.com/wei-xiaowei_1/tsfm-acpe", "branch": "experiment-minimal-verify",
           "gitee_path": DEST_REL,
           "policy": "大权重(*.pt>50MB)与*.npz按原仓库gitignore不入Gitee，本地完整留存；本清单路径+大小+SHA256",
           "n_files": len(manifest), "n_gitee": sum(1 for m in manifest if m["in_gitee"]),
           "n_local_only": sum(1 for m in manifest if not m["in_gitee"]),
           "big_weights_count": len(big), "big_weights_bytes": sum(m["size"] for m in big),
           "total_bytes": sum(m["size"] for m in manifest),
           "files": manifest}
    json.dump(man, open(os.path.join(DEST, "SHA256_MANIFEST.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# SHA256 全量归档清单（t11 整合交付）", "",
         f"- 总文件 {man['n_files']}（{man['total_bytes']/1e9:.2f} GB）；入Gitee {man['n_gitee']}；仅本地 {man['n_local_only']}。",
         f"- 大权重(>50MB .pt) {len(big)} 个共 {man['big_weights_bytes']/1e9:.2f} GB 本地完整留存，路径+SHA256见JSON。",
         "- 排除：_archive_cleanup_20261217、patch脚本、roll_archive.py(captain管控)、*.npz/*.pt(gitignore)。",
         "- 校验：sha256sum 与 SHA256_MANIFEST.json 比对。", "",
         "| 组 | 大权重文件 | 大小(MB) | SHA256(前16) |", "|---|---|---|---|"]
    for m in sorted(big, key=lambda x: x["path"]):
        L.append(f"| {m['path'].split('/')[0]} | {m['path']} | {m['size']/1e6:.1f} | {m['sha256'][:16]} |")
    open(os.path.join(DEST, "SHA256_MANIFEST.md"), "w", encoding="utf-8", newline="").write("\n".join(L))
    print(f"prepare: copied/updated={n_copied} manifest={len(manifest)} gitee={man['n_gitee']} big={len(big)} ({man['big_weights_bytes']/1e9:.2f} GB) total={man['total_bytes']/1e9:.2f} GB")

def git(*args):
    r = subprocess.run(["git", "-C", REPO, "-c", "core.quotepath=false"] + list(args), capture_output=True)
    o = r.stdout.decode("utf-8", "replace"); e = r.stderr.decode("utf-8", "replace")
    print(o[-1500:])
    if e.strip(): print("[git stderr]", e[-500:])
    return r.returncode

def commit():
    msg = ("t11整合交付：全量完成实验归档同步（G1-G6/P1A-B-C/T16/T17/T18/T19整机+unit_holdout/T20/T21_N1+round1-6/T22/诊断t25t26/T24八数据集三分析）\n"
           "- 服务器2438件+脚本332件逐件SHA256双端核验；本地归档2604+件100.66GB全量清单SHA256_MANIFEST重建\n"
           "- T17训练15/15+补评5折补齐（leave5_s123+supplement_eval）；_log_preserve旁路留存12件+OOM exit1×10证据\n"
           "- 诊断/恢复原件250件3.51GB（DS04_456_diag/G4_repr_diag/T19 channel_recovery含allclose隔离标记）\n"
           "- logs_doc实验日志全量+_server_code脚本更新+T24分析包+T10/T11统计准备件+归档证据\n"
           "- 大权重与npz按原仓库gitignore不入Gitee仅清单；排除_archive_cleanup与patch；roll_archive.py由captain管控\n"
           "- 待Codex放行项标注：T19隔离+rules未独立标定/T20 pending_review/DS08c与T19多种子未放行")
    git("add", "-A")
    rc = git("commit", "-m", msg)
    git("push", "origin", "experiment-minimal-verify")
    git("log", "--oneline", "-1")
    git("ls-remote", "origin", "experiment-minimal-verify")
    return rc

if __name__ == "__main__":
    if sys.argv[1] == "prepare": prepare()
    elif sys.argv[1] == "commit": sys.exit(commit())