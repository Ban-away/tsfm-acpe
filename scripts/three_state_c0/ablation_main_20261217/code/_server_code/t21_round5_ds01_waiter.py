# -*- coding: utf-8 -*-
"""DS01 round5字节门控等待器（Codex23:35,8项DS01 full/no×123-2024,禁42）。
原N1/T19正式优先：等原队列(round1-4/T19)无可发车pending→DS01才接。
容量字节门控(非df取整)：free_bytes+已校验可释放>=待写峰值才发车,不足排队待容量(归档释放自动接),禁抢跑。
发车前字节核算+free GPU+per-tag锁。独立目录R5,禁改round4。"""
import os, sys, json, subprocess, time, io, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
R5 = f"{BASE}/T21_noncross_round5_DS01"
PY = "/root/miniconda3/bin/python"
ORIG_DIRS = [f"{BASE}/T21_noncross_round1", f"{BASE}/T21_noncross_round2", f"{BASE}/T21_noncross_round3_DS02",
             f"{BASE}/T21_noncross_round4_N1", f"{BASE}/T19_unit_holdout"]
SEEDS = [123, 456, 789, 2024]
DS01_PEAK_BYTES = int(3.7 * 1024**3)   # DS01 8项待写~3.7G
DIAG_PEAK_BYTES = int(2.8 * 1024**3)   # 诊断滚动峰值2.8G
SAFETY_BYTES = int(1.0 * 1024**3)
def log(m):
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(f"{R5}/logs/waiter.log", "a") as f:
        f.write(line + "\n")
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def free_bytes():
    st = os.statvfs("/root/autodl-tmp")
    return st.f_bavail * st.f_frsize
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
def orig_tag_set():
    # 原队列精确tag集（round1-4/T19清单,排除R5自身, Codex23:39①）
    tags = set()
    for d in ORIG_DIRS:
        mp = f"{d}/first42_expected.json"
        if os.path.exists(mp):
            tags.update(json.load(open(mp)).get("tags", []))
    return tags
def tag_running(tag, ps):
    # 检测tag是否当前在训（T19用t19_runner --variant/--arm,N1用p0_ncm --tag,Codex修GPU1误判）
    if tag.startswith("t19_"):
        parts = tag.split("_")   # t19_{V}_{A}_s42
        v, a = parts[1], parts[2]
        return any("t19_runner.py" in l and f"--variant {v}" in l and f"--arm {a}" in l and "grep" not in l for l in ps.split("\n"))
    return any("p0_ncm.py" in l and f"--tag {tag}" in l and "grep" not in l for l in ps.split("\n"))
def orig_launchable_pending():
    ps = ps_aux()
    unified_alive = any("t21_unified_scheduler.py" in l and "grep" not in l and "_fix" not in l for l in ps.split("\n"))
    if unified_alive:
        # 统一调度器在跑→仅真launchable pending（非终态非在训依赖就绪）;在训项占其卡不算pending（修GPU1误判）
        for d in ORIG_DIRS:
            mp = f"{d}/first42_expected.json"
            if not os.path.exists(mp):
                continue
            for tag in json.load(open(mp)).get("tags", []):
                if tag_terminal(d, tag) or os.path.exists(f"{d}/per_seed/{tag}.blocked.json"):
                    continue
                if tag_running(tag, ps):
                    continue   # 在训项非launchable（占其卡,空卡可给round5）
                if "cnnae" in tag:
                    seed = tag.split("_s")[-1]
                    fp = f"{BASE}/T21_noncross_round3_DS02/per_seed/nc_DS02_full_s{seed}.json"
                    if not (_valid_json(fp) and json.load(open(fp)).get("converged")):
                        continue
                return True   # 真launchable pending→原将抢空卡
        return False
    # 调度器消失但有未完项（非终态非blocked）→待核禁启动
    for d in ORIG_DIRS:
        mp = f"{d}/first42_expected.json"
        if not os.path.exists(mp):
            continue
        for tag in json.load(open(mp)).get("tags", []):
            if not (tag_terminal(d, tag) or os.path.exists(f"{d}/per_seed/{tag}.blocked.json")):
                return True
    return False
def free_gpu(exclude=()):
    mem = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    ps = ps_aux()
    for l in mem.strip().split("\n"):
        g, m = l.split(",")
        g = g.strip()
        if g in exclude or int(m.strip()) >= 500:
            continue
        if any(f"--gpu {g}" in x and ("p0_ncm" in x or "t21_noncross" in x or "t19_runner" in x or "p1a_cnnae" in x) and "grep" not in x for x in ps.split("\n")):
            continue
        if any(f"run_chain {g} " in x and "grep" not in x for x in ps.split("\n")):
            continue
        return g
    return None
try:
    os.mkdir(f"{R5}/.waiter_lock")
except FileExistsError:
    log("已有round5等待器实例,退出"); sys.exit(0)
log("DS01 round5字节门控等待器启动,原N1/T19优先+容量核算")
TASKS = [(a, s, f"nc_DS01_{a}_s{s}") for a in ["full", "no"] for s in SEEDS]
done = set(); attempted = set(); procs = {}; gpu_busy = set()
while True:
    for tag, (p, g) in list(procs.items()):
        rc = p.poll()   # 正式不terminate,运行自然完成
        if rc is not None:
            if tag_terminal(R5, tag):
                done.add(tag); log(f"{tag} exit={rc}终态")
            else:
                attempted.add(tag); log(f"{tag} exit={rc}缺产物待人工(失败停该项)")
            gpu_busy.discard(g); del procs[tag]
    if orig_launchable_pending():
        time.sleep(60); continue   # 原N1/T19优先
    fb = free_bytes()
    completed = sum(1 for _, _, t in TASKS if tag_terminal(R5, t))
    remaining = len(TASKS) - completed
    need = int(remaining * (3.7 / 8) * 1024**3) + SAFETY_BYTES
    if fb < need:
        log(f"容量不足free={fb/1024**3:.2f}GiB<需{need/1024**3:.2f}GiB(DS01剩{remaining}项+safety1G)→排队待归档")
        time.sleep(120); continue
    # 并行多卡发车（独立tag锁,安全后多张真正空卡并行,Codex mandate GPU不空转）
    _ps_loop = ps_aux()
    for a, s, tag in TASKS:
        if tag in done or tag in attempted or tag in procs:
            continue
        if tag_terminal(R5, tag):
            done.add(tag); continue
        if tag_running(tag, _ps_loop):
            continue   # 重启后孤儿在训任务跳过防重launch
        if orig_launchable_pending():
            break
        g = free_gpu(exclude=gpu_busy)
        if g is None:
            break
        if free_bytes() < need:
            break
        log(f"launch {tag} GPU{g} free={free_bytes()/1024**3:.2f}GiB（字节门控通过,并行）")
        p = subprocess.Popen([PY, f"{S}/t21_noncross_runner.py", "--dataset", "DS01", "--arm", a, "--gpu", g, "--seed", str(s), "--out-dir", R5],
                             stdout=open(f"{R5}/logs/{tag}.outer.log", "w"), stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
        procs[tag] = (p, g); gpu_busy.add(g); attempted.add(tag)
    if len(done) >= len(TASKS):
        log("DS01 round5全终态"); break
    if all(t in done or t in attempted for _, _, t in TASKS) and not procs:
        log("DS01 round5全尝试完毕待人工"); break
    time.sleep(30)
log("DS01_ROUND5_WAITER_DONE")
