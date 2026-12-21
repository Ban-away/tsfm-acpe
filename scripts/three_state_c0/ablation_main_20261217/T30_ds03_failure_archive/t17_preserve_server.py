# -*- coding: utf-8 -*-
"""t17 日志旁路留存（服务器端执行）：cp -p 现存 outer.log/schedule.log → _log_preserve/ 带时间戳，
sha256 清单；不动现有链（不截断不覆盖在训日志）；搜OOM/exit1证据；列目录状态。"""
import os, shutil, hashlib, time, json, glob
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo"
os.chdir(BASE)
TS = time.strftime("%Y%m%d_%H%M%S")
os.makedirs("_log_preserve", exist_ok=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()
preserved = []
for f in sorted(glob.glob("logs/*.log")):
    b = os.path.basename(f)
    dst = f"_log_preserve/{b}.preserve_{TS}"
    shutil.copy2(f, dst)
    preserved.append({"src": f, "preserved": dst, "size": os.path.getsize(dst),
                      "sha256": sha(dst), "src_sha256_at_copy": sha(f), "src_mtime": time.strftime("%F %T", time.localtime(os.path.getmtime(f)))})
with open(f"_log_preserve/SHA256SUMS_{TS}.txt", "w") as fh:
    for p in preserved:
        fh.write(p["sha256"] + "  " + os.path.basename(p["preserved"]) + "\n")
print("PRESERVED", len(preserved), "TS=" + TS)
for p in preserved:
    print(" ", p["preserved"], p["size"], p["sha256"][:16], "src_mtime=" + p["src_mtime"])
print("=== DIRS ===")
for d in ("summary", "configs", "checkpoints", "per_seed", "raw_scores"):
    fs = sorted(os.listdir(d)) if os.path.isdir(d) else []
    print(d, len(fs), fs[:30])
print("=== OOM/exit1 search ===")
hits = []
for dp, dn, fn in os.walk(BASE):
    if "_log_preserve" in dp: continue
    for f in fn:
        if f.endswith((".json", ".log", ".txt", ".md")):
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) > 5_000_000: continue
                txt = open(p, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            low = txt.lower()
            if "oom" in low or "out of memory" in low or '"exit_code": 1' in txt or "exit=1" in low or "cuda error" in low:
                hits.append(os.path.relpath(p, BASE))
print("hits:", hits[:40])
print("=== schedule.log ===")
print(open("logs/schedule.log", encoding="utf-8", errors="replace").read()[:800])
json.dump({"ts": TS, "preserved": preserved, "oom_hits": hits}, open("/root/t17_preserve_report.json", "w"), ensure_ascii=False, indent=1)
print("T17_PRESERVE_DONE")