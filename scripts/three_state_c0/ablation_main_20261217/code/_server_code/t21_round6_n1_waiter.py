# -*- coding: utf-8 -*-
"""N1 round6等待器（Codex03:38修复,32项DS03/05/06/08a full/no×123-2024,禁42/DS01/DS08c/T19）。
原T19/DS01(round5)/round1-4正式优先。orig_launchable_pending加tag_running排除在训项(仅真launchable)。
并行多卡(procs+gpu_busy+free_gpu(exclude)独立tag锁)。容量动态在途核算(非remaining×0.46虚高)：
(在途procs+新发车)×实际最大权重0.46G(encoder456MiB+head8.5MiB)+原子临时+1G安全量,不足等归档释放禁降安全余量。
仅无更早可发车任务且互斥时用真正空卡禁抢卡。核实际文件SHA。失败分列。独立目录R6禁改round4/5。"""
import os, sys, json, subprocess, time, io, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
R6 = f"{BASE}/T21_noncross_round6_N1"
PY = "/root/miniconda3/bin/python"
ORIG_DIRS = [f"{BASE}/T21_noncross_round1", f"{BASE}/T21_noncross_round2", f"{BASE}/T21_noncross_round3_DS02",
             f"{BASE}/T21_noncross_round4_N1", f"{BASE}/T19_unit_holdout", f"{BASE}/T21_noncross_round5_DS01"]
DS = ["DS03", "DS05", "DS06", "DS08a"]; SEEDS = [123, 456, 789, 2024]
PER_ITEM_BYTES = int(0.46 * 1024**3)   # encoder456MiB+head8.5MiB≈0.46G/项
PER_ITEM_UPPER_BYTES = int(0.5 * 1024**3)   # 实测上界向上预留含日志(DS03首种494340386B≈0.4604GiB+日志,Codex03:41①)
SAFETY_BYTES = int(1.0 * 1024**3)
LICENSE_VER = "5f7c72a497b670d354c66438eedcc45de47376b5"
LICENSE_P0_SHA = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
LICENSE_RUNNER_SHA = "38ee13f647d01a115dd518971851c5e3978427cc28f60ccffe2b27bc5c072f6d"
def cross_queue_inflight():
    # 跨队列在途核算（Codex03:41①）：所有队列在途训练进程(N1/DS01 p0_ncm + T19 t19_runner)+孤儿
    ps = ps_aux()
    return sum(1 for l in ps.split("\n")
               if (("p0_ncm.py" in l and "--tag" in l) or ("t19_runner.py" in l and "--variant" in l)) and "grep" not in l)
def sha_license_ok():
    # 启动前核HEAD+p0_ncm SHA+runner SHA三者对照许可表（Codex03:41②）
    head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
    rn = hashlib.sha256(open(f"{S}/t21_noncross_runner.py", "rb").read()).hexdigest()
    return head == LICENSE_VER and p0 == LICENSE_P0_SHA and rn == LICENSE_RUNNER_SHA
def log(m):
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(f"{R6}/logs/waiter.log", "a") as f:
        f.write(line + "\n")
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def free_bytes():
    st = os.statvfs("/root/autodl-tmp"); return st.f_bavail * st.f_frsize
def _valid_json(p):
    try:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return False
        d = json.load(open(p)); return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False
def tag_terminal(d, tag):
    pp = f"{d}/per_seed/{tag}.json"; fp = f"{d}/per_seed/{tag}.FAILED.json"; bp = f"{d}/per_seed/{tag}.blocked.json"
    if _valid_json(pp):
        s = json.load(open(pp))
        if s.get("converged") or s.get("status") in ("converged", "diverged", "failed"):
            return True
    return _valid_json(fp) or _valid_json(bp)
def tag_running(tag, ps):
    if tag.startswith("t19_"):
        parts = tag.split("_"); v, a = parts[1], parts[2]
        return any("t19_runner.py" in l and f"--variant {v}" in l and f"--arm {a}" in l and "grep" not in l for l in ps.split("\n"))
    return any("p0_ncm.py" in l and f"--tag {tag}" in l and "grep" not in l for l in ps.split("\n"))
def orig_launchable_pending():
    ps = ps_aux()
    unified_alive = any("t21_unified_scheduler.py" in l and "grep" not in l and "_fix" not in l for l in ps.split("\n"))
    if unified_alive:
        for d in ORIG_DIRS:
            mp = f"{d}/first42_expected.json"
            if not os.path.exists(mp):
                continue
            for tag in json.load(open(mp)).get("tags", []):
                if tag_terminal(d, tag) or os.path.exists(f"{d}/per_seed/{tag}.blocked.json"):
                    continue
                if tag_running(tag, ps):
                    continue   # 在训项非launchable（DS01/T19在训排除,修全等误判）
                if "cnnae" in tag:
                    seed = tag.split("_s")[-1]
                    fp = f"{BASE}/T21_noncross_round3_DS02/per_seed/nc_DS02_full_s{seed}.json"
                    if not (_valid_json(fp) and json.load(open(fp)).get("converged")):
                        continue
                return True
        return False
    # 调度器退出须查未启动项（非漏查）：非终态非blocked非在训→待核
    for d in ORIG_DIRS:
        mp = f"{d}/first42_expected.json"
        if not os.path.exists(mp):
            continue
        for tag in json.load(open(mp)).get("tags", []):
            if not (tag_terminal(d, tag) or os.path.exists(f"{d}/per_seed/{tag}.blocked.json")):
                if not tag_running(tag, ps):
                    return True   # 未启动未完项→待核禁启动
    return False
def free_gpu(exclude=()):
    mem = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    ps = ps_aux()
    for l in mem.strip().split("\n"):
        g, m = l.split(","); g = g.strip()
        if g in exclude or int(m.strip()) >= 500:
            continue
        if any(f"--gpu {g}" in x and ("p0_ncm" in x or "t21_noncross" in x or "t19_runner" in x or "p1a_cnnae" in x) and "grep" not in x for x in ps.split("\n")):
            continue
        if any(f"run_chain {g} " in x and "grep" not in x for x in ps.split("\n")):
            continue
        return g
    return None
try:
    os.mkdir(f"{R6}/.waiter_lock")
except FileExistsError:
    log("已有round6等待器实例,退出"); sys.exit(0)
log("N1 round6等待器启动(Codex03:41修复),原T19/DS01优先+并行多卡+跨队列动态容量+SHA旁路")
log(f"SHA许可校验 HEAD+p0_ncm+runner三者={'PASS' if sha_license_ok() else 'FAIL待核'}")
TASKS = [(ds, a, s, f"nc_{ds}_{a}_s{s}") for ds in DS for a in ["full", "no"] for s in SEEDS]
done = set(); attempted = set(); procs = {}; gpu_busy = set()
while True:
    for tag, (p, g) in list(procs.items()):
        rc = p.poll()   # 正式不terminate
        if rc is not None:
            if tag_terminal(R6, tag):
                done.add(tag); log(f"{tag} exit={rc}终态")
            else:
                attempted.add(tag); log(f"{tag} exit={rc}缺产物待人工(失败分列)")
            gpu_busy.discard(g); del procs[tag]
    if orig_launchable_pending():
        time.sleep(60); continue
    # 跨队列动态在途容量核算（Codex03:41①）：计所有队列在途(DS01/T19/round6)+孤儿+原子临时,实测上界向上预留
    inflight = max(len(procs), cross_queue_inflight())
    need = int((inflight + 1) * PER_ITEM_UPPER_BYTES) + SAFETY_BYTES
    fb = free_bytes()
    if fb < need:
        log(f"容量不足free={fb/1024**3:.2f}GiB<需{need/1024**3:.2f}GiB(跨队列在途{inflight}+新1项×0.5G上界含日志+safety1G)→等归档释放禁降安全余量")
        time.sleep(120); continue
    _ps_loop = ps_aux()
    for ds, a, s, tag in TASKS:
        if tag in done or tag in attempted or tag in procs:
            continue
        if tag_terminal(R6, tag):
            done.add(tag); continue
        if tag_running(tag, _ps_loop):
            continue   # 孤儿在训跳过防重
        if orig_launchable_pending():
            break
        g = free_gpu(exclude=gpu_busy)
        if g is None:
            break
        if free_bytes() < int((max(len(procs), cross_queue_inflight()) + 1) * PER_ITEM_UPPER_BYTES) + SAFETY_BYTES:
            break
        log(f"launch {tag} GPU{g} free={free_bytes()/1024**3:.2f}GiB(在途{len(procs)}动态容量通过,并行)")
        p = subprocess.Popen([PY, f"{S}/t21_noncross_runner.py", "--dataset", ds, "--arm", a, "--gpu", g, "--seed", str(s), "--out-dir", R6],
                             stdout=open(f"{R6}/logs/{tag}.outer.log", "w"), stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
        procs[tag] = (p, g); gpu_busy.add(g); attempted.add(tag)
    if len(done) >= len(TASKS):
        log("round6全终态"); break
    if all(t in done or t in attempted for _, _, _, t in TASKS) and not procs:
        log("round6全尝试完毕待人工"); break
    time.sleep(30)
log("ROUND6_WAITER_DONE")
