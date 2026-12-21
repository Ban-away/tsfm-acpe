# -*- coding: utf-8 -*-
"""统一安全调度器（Codex16:02/16:04单调度器逐卡自然交卡）：round3 DS02(12)+round4 N1(12)+T19整机(10)=34项。
安全判卡：mem<500 + 无runner --gpu该卡 + round2对应4项终态核清 + gpu_busy未占（按实际子进程+前序终态,非父shell字符串）。
CNN-AE须同种子full成功+config/per_seed/npz齐全。监控退出码非零→FAILED不重训。单实例。HEAD5f7c72a。"""
import os, sys, json, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
R2 = f"{BASE}/T21_noncross_round2"; R3 = f"{BASE}/T21_noncross_round3_DS02"
R4 = f"{BASE}/T21_noncross_round4_N1"; T19D = f"{BASE}/T19_unit_holdout"
PY = "/root/miniconda3/bin/python"
SEEDS = [123, 456, 789, 2024]
# round2 GPU→4项终态映射（判卡用）
R2_GPU_TAGS = {
    "0": [f"nc_DS04_full_s{s}" for s in SEEDS], "1": [f"nc_DS04_no_s{s}" for s in SEEDS],
    "2": [f"nc_DS07_full_s{s}" for s in SEEDS], "3": [f"nc_DS07_no_s{s}" for s in SEEDS]}
# PENDING: (kind, dir, ds_or_variant, arm, seed, tag)
PENDING = []
for s in SEEDS:   # round3 DS02交错
    PENDING.append(("ncm", R3, "DS02", "full", s, f"nc_DS02_full_s{s}"))
    PENDING.append(("ncm", R3, "DS02", "no", s, f"nc_DS02_no_s{s}"))
    PENDING.append(("cnnae", R3, "DS02", "cnnae", s, f"nc_DS02_cnnae_s{s}"))
for ds in ["DS01", "DS03", "DS05", "DS06", "DS08a", "DS08c"]:   # round4 N1
    PENDING.append(("ncm", R4, ds, "full", 42, f"nc_{ds}_full_s42"))
    PENDING.append(("ncm", R4, ds, "no", 42, f"nc_{ds}_no_s42"))
for v in ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"]:   # T19整机HPTLPT先
    PENDING.append(("t19uh", T19D, v, "full", 42, f"t19_{v}_full_s42"))
    PENDING.append(("t19uh", T19D, v, "no", 42, f"t19_{v}_no_s42"))
gpu_busy = {}; procs = {}
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {l.split(",")[0].strip(): int(l.split(",")[1].strip()) for l in out.strip().split("\n")}
def term(d, tag):
    return os.path.exists(f"{d}/per_seed/{tag}.json") or os.path.exists(f"{d}/per_seed/{tag}.FAILED.json")
def safe_free_gpus():
    mem = gpu_mem(); ps = ps_aux(); free = []
    for g in ["0", "1", "2", "3"]:
        if mem.get(g, 99999) >= 500 or g in gpu_busy:
            continue
        # round2对应4项须全终态（前序核清）
        if not all(term(R2, t) for t in R2_GPU_TAGS[g]):
            continue
        # 无runner --gpu该卡（实际子进程）
        if any(("t21_noncross_runner" in l or "t19_runner" in l or "p1a_cnnae" in l) and f"--gpu {g}" in l and "grep" not in l
               for l in ps.split("\n")):
            continue
        free.append(g)
    return free
def full_ready(s):
    tag = f"nc_DS02_full_s{s}"; psp = f"{R3}/per_seed/{tag}.json"; cfgp = f"{R3}/configs/{tag}.json"
    if not (os.path.exists(psp) and os.path.exists(cfgp)):
        return False
    ps = json.load(open(psp))
    if not ps.get("converged"):
        return False
    npzp = ps.get("raw_score_path")
    return bool(npzp and os.path.exists(npzp))
def cmd_for(kind, d, x, arm, s, tag, gpu):
    if kind == "ncm":
        return [PY, f"{S}/t21_noncross_runner.py", "--dataset", x, "--arm", arm, "--gpu", gpu, "--seed", str(s), "--out-dir", d]
    if kind == "cnnae":
        return [PY, f"{S}/p1a_cnnae.py", "--noncross-flight", "--key-check-tag", f"nc_DS02_full_s{s}", "--tag", tag, "--gpu", gpu, "--seed", str(s), "--out-dir", d]
    if kind == "t19uh":
        return [PY, f"{S}/t19_runner.py", "--unit-holdout", "--noncross-flight", "--variant", x, "--arm", arm, "--gpu", gpu, "--seed", str(s), "--out-dir", d]
try:
    os.mkdir(f"{BASE}/.unified_scheduler_lock")
except FileExistsError:
    print("已有统一调度器实例,退出", flush=True); sys.exit(0)
while True:
    for tag, (p, g, d) in list(procs.items()):
        rc = p.poll()
        if rc is not None:
            if not term(d, tag):
                # 先grep p0_ncm.py --tag {tag}实际子进程活跃→活跃则不判no_product(仍在训,修同类进程检测bug)
                _ps = ps_aux()
                if any("p0_ncm.py" in l and f"--tag {tag}" in l and "grep" not in l for l in _ps.split("\n")):
                    print(f"[{tag}] runner exit={rc}但p0_ncm子进程仍在训→不判no_product", flush=True)
                    gpu_busy.pop(g, None); del procs[tag]; continue
                # p0_ncm子进程已退出+无终态产物→no_product FAILED;保留已有详细FAILED不覆盖
                fp = f"{d}/per_seed/{tag}.FAILED.json"
                rec = {"tag": tag, "exit_code": rc, "status": "failed",
                       "reason": "no_product" if rc == 0 else "nonzero_exit", "time": time.strftime("%F %T")}
                if os.path.exists(fp):
                    json.dump(rec, open(f"{d}/per_seed/{tag}.outer_exit.json", "w"))
                else:
                    json.dump(rec, open(fp, "w"))
                print(f"[{tag}] exit={rc} p0_ncm已退出无产物→FAILED不重训", flush=True)
            gpu_busy.pop(g, None); del procs[tag]
    fg = safe_free_gpus()
    _ps_loop = ps_aux()   # 每轮一次进程快照
    _running_tags = set()
    for l in _ps_loop.split("\n"):
        if "p0_ncm.py" in l and "--tag" in l and "grep" not in l:
            pp = l.split()
            if "--tag" in pp:
                _running_tags.add(pp[pp.index("--tag") + 1])
    for item in PENDING[:]:
        kind, d, x, arm, s, tag = item
        if term(d, tag):
            PENDING.remove(item); continue
        if tag in procs:
            continue
        if tag in _running_tags:
            continue   # 外部p0_ncm子进程在训(重启后procs丢失跟踪)→跳过不重launch
        if kind == "cnnae":
            if os.path.exists(f"{R3}/per_seed/nc_DS02_full_s{s}.FAILED.json"):
                # 依赖full失败→blocked单列移出PENDING(队尾可退出,禁跳过依赖训练或伪造终态,Codex16:38)
                bp = f"{d}/per_seed/{tag}.blocked.json"
                if not os.path.exists(bp):
                    json.dump({"tag": tag, "status": "blocked", "reason": "full_dependency_failed",
                               "time": time.strftime("%F %T")}, open(bp, "w"))
                print(f"[{tag}] full依赖失败→blocked单列移出PENDING", flush=True)
                PENDING.remove(item); continue
            if not full_ready(s):
                continue   # 正常等待full就绪
        if fg:
            gpu = fg.pop(0)
            p = subprocess.Popen(cmd_for(kind, d, x, arm, s, tag, gpu),
                                 stdout=open(f"{d}/logs/sched_{tag}.log", "w"), stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
            procs[tag] = (p, gpu, d); gpu_busy[gpu] = tag
            print(f"launched {tag} GPU{gpu} pid={p.pid} {time.strftime('%F %T')}", flush=True)
    if not PENDING and not procs:
        break
    time.sleep(30)
print("UNIFIED_ALL_TERMINAL", flush=True)
