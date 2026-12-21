# -*- coding: utf-8 -*-
"""t25/t26诊断保守idle等待器v2（Codex19:16/19:20修复）。
formal_active：锁按tag核实有效终态(per_seed收敛/FAILED/blocked)+无活进程(p0_ncm --tag)→历史记录不忙;
未知锁(无终态)/缺清单/空清单/活跃正式调度/进程→忙等待。勿删锁。
非阻塞Popen+运行中监控正式需求退让(正式新增需求诊断立即退让terminate)。
一次性尝试记录(防120s重跑覆盖日志)+重启防重(唯一实例锁)+退出码/摘要/异常证据匹配核验(摘要核内容非仅存在)。
正式各组项数round1=9/round2=16/round3=12/round4=12/T19=10。禁写正式FAILED。不动正式44178/任务/锁。"""
import os, sys, json, subprocess, time, io, hashlib, signal
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
PY = "/root/miniconda3/bin/python"
T25D = f"{BASE}/DS04_456_diag"; T26D = f"{BASE}/G4_repr_diag"
FORMAL_DIRS = {"round1": (f"{BASE}/T21_noncross_round1", 9), "round2": (f"{BASE}/T21_noncross_round2", 16),
               "round3": (f"{BASE}/T21_noncross_round3_DS02", 12), "round4": (f"{BASE}/T21_noncross_round4_N1", 12),
               "T19": (f"{BASE}/T19_unit_holdout", 10), "round5_DS01": (f"{BASE}/T21_noncross_round5_DS01", 8),
               "round6_N1": (f"{BASE}/T21_noncross_round6_N1", 32)}
def log(m):
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(f"{BASE}/t25_t26_idle_waiter_v2.log", "a") as f:
        f.write(line + "\n")
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {l.split(",")[0].strip(): int(l.split(",")[1].strip()) for l in out.strip().split("\n")}
def _valid_json(p):
    # 零字节/空白/不可解析json非可信（Codex19:23）
    try:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return False
        d = json.load(open(p))
        return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False
def tag_terminal(d, tag):
    pp = f"{d}/per_seed/{tag}.json"; fp = f"{d}/per_seed/{tag}.FAILED.json"; bp = f"{d}/per_seed/{tag}.blocked.json"
    if _valid_json(pp):
        s = json.load(open(pp))
        if s.get("converged") or s.get("status") in ("converged", "diverged", "failed"):
            return True
    if _valid_json(fp):
        return True
    if _valid_json(bp):
        return True
    return False   # 零字节/空白/不可解析→非可信终态
def p0_tag_active(ps, tag):
    return any("p0_ncm.py" in l and f"--tag {tag}" in l and "grep" not in l for l in ps.split("\n"))
def formal_active():
    ps = ps_aux()
    if any("t21_unified_scheduler.py" in l and "grep" not in l and "_fix" not in l for l in ps.split("\n")):
        return True
    if any("p0_ncm.py" in l and "--tag" in l and ("nc_" in l or "t19_" in l) and "grep" not in l for l in ps.split("\n")):
        return True
    if any(("t21_noncross_runner" in l or "t19_runner" in l or "p1a_cnnae" in l) and "grep" not in l for l in ps.split("\n")):
        return True
    # 锁按tag核实：有效终态+无活进程→历史不忙;未知锁(无终态)→忙等待（勿删锁）
    for name, (d, cnt) in FORMAL_DIRS.items():
        if not os.path.isdir(d):
            continue
        for e in os.listdir(d):
            if e.startswith(".lock_"):
                tag = e[6:]
                if not tag_terminal(d, tag):
                    return True   # 未知锁无终态→等待
                if p0_tag_active(ps, tag):
                    return True   # 锁对应进程仍活跃→忙
    return False
def formal_all_terminal():
    # 本轮正式清单逐项可信终态（缺清单/空/重复/项数不符→False待核,Codex01:45①②）
    for name, (d, cnt) in FORMAL_DIRS.items():
        mp = f"{d}/first42_expected.json"
        if not os.path.exists(mp):
            return False   # 缺清单→待核
        tags = json.load(open(mp)).get("tags", [])
        if not tags or len(tags) != cnt or len(set(tags)) != len(tags):
            return False   # 空/项数不符/重复→待核
        for tag in tags:
            if not (tag_terminal(d, tag) or os.path.exists(f"{d}/per_seed/{tag}.blocked.json")):
                return False   # 未完项（含调度器消失未完项/依赖未决）→禁启动
    return True
def tag_running(tag, ps):
    # 在训项检测（T19 t19_runner --variant/--arm + N1/DS01 p0_ncm --tag）,在训占其卡不阻塞其他空卡
    if tag.startswith("t19_"):
        parts = tag.split("_"); v, a = parts[1], parts[2]
        return any("t19_runner.py" in l and f"--variant {v}" in l and f"--arm {a}" in l and "grep" not in l for l in ps.split("\n"))
    return any("p0_ncm.py" in l and f"--tag {tag}" in l and "grep" not in l for l in ps.split("\n"))
def formal_has_launchable_pending():
    # 清单缺失/空/重复/项数不符→禁启动待核;依赖未决→禁启动;在训项排除（仅真launchable pending阻塞,Codex mandate GPU不空转）
    ps = ps_aux()
    for name, (d, cnt) in FORMAL_DIRS.items():
        mp = f"{d}/first42_expected.json"
        if not os.path.exists(mp):
            return True   # 缺清单→待核禁启动
        tags = json.load(open(mp)).get("tags", [])
        if not tags or len(tags) != cnt or len(set(tags)) != len(tags):
            return True   # 空/项数不符/重复→待核禁启动
        for tag in tags:
            if tag_terminal(d, tag) or os.path.exists(f"{d}/per_seed/{tag}.blocked.json"):
                continue
            if tag_running(tag, ps):
                continue   # 在训项非launchable（占其卡,其他空卡可诊断）
            if "cnnae" in tag:
                seed = tag.split("_s")[-1]
                if not summary_full_ready(d, f"nc_DS02_full_s{seed}"):
                    return True   # 依赖未决→禁启动
            return True   # 有真可发车正式pending
    return False
def summary_full_ready(d, fulltag):
    pp = f"{d}/per_seed/{fulltag}.json"
    return _valid_json(pp) and json.load(open(pp)).get("converged")
def formal_queue_busy():
    # Codex15:36①离线修复：恢复formal_active(活动进程/锁)+formal_all_terminal(正式清单全终态)+launchable_pending三重校验
    # 严禁重启诊断（T25/26已退出）,仅离线修脚本防未来误发车
    return formal_active() or formal_has_launchable_pending() or not formal_all_terminal()
def fresh_free_gpu(exclude=()):
    mem = gpu_mem(); ps = ps_aux()
    for g in ["0", "1", "2", "3"]:
        if g in exclude or mem.get(g, 99999) >= 500:
            continue
        if any(f"--gpu {g}" in l and ("p0_ncm" in l or "t21_noncross" in l or "t19_runner" in l or "p1a_cnnae" in l or "t25_ds04" in l or "t26_g4" in l) and "grep" not in l for l in ps.split("\n")):
            continue
        if any(f"run_chain {g} " in l and "grep" not in l for l in ps.split("\n")):
            continue
        return g
    return None
def disk_ok():
    # 诊断侧逐次实际字节核算（Codex01:45③,非df -BG取整）：剩余诊断写入峰值5.44G(3tag×1.36+原子临时1.36)+1G安全量
    st = os.statvfs("/root/autodl-tmp")
    fb = st.f_bavail * st.f_frsize
    diag_peak = int(5.44 * 1024**3) + int(1.0 * 1024**3)
    return fb >= diag_peak
def version_ok():
    head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
    return head == "5f7c72a497b670d354c66438eedcc45de47376b5" and p0 == "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
def summary_valid(d, tag):
    # 摘要核内容（Codex11:37③）：异常须outer_exit存在+rc==3+首异常JSON可解析核批次/轮次/留证;正常rc0;未知stop_reason待复核
    sp = f"{d}/per_seed/{tag}_diag_summary.json"; op = f"{d}/per_seed/{tag}.outer_exit.json"
    if not _valid_json(sp):
        return False
    s = json.load(open(sp)); sr = s.get("stop_reason")
    if sr == "non_finite_or_divergence":
        if not _valid_json(op):
            return False   # 缺outer_exit→待复核
        o = json.load(open(op))
        if o.get("stop_reason") != sr or o.get("outer_exit_code") != 3:
            return False   # 异常须rc==3
        if not s.get("first_anomaly_saved"):
            return False
        ap = f"{d}/diag_batches/{tag}_first_anomaly.json"
        if not _valid_json(ap):
            return False   # 首异常JSON须可解析
        a = json.load(open(ap))
        if not (isinstance(a.get("ep"), int) and isinstance(a.get("batch"), int) and a.get("record")):
            return False   # 核批次/轮次/留证
        return True
    if sr == "max_diag_ep_reached_no_anomaly":
        if _valid_json(op):
            o = json.load(open(op))
            if o.get("stop_reason") != sr or o.get("outer_exit_code") != 0:
                return False   # 正常至50轮须rc0
        return True
    return False   # 未知stop_reason→待复核非valid
try:
    os.mkdir(f"{BASE}/.t25_t26_idle_lock_v2")
except FileExistsError:
    log("已有v2等待器实例,退出（重启防重）"); sys.exit(0)
log("t25/t26保守idle等待器v2(19:20修复)启动")
TASKS = [("t25_ds04_456_diag.py", ["--arm", "full"], T25D, "diag_DS04_full_s456"),
         ("t25_ds04_456_diag.py", ["--arm", "no"], T25D, "diag_DS04_no_s456"),
         ("t26_g4_repr_diag.py", [], T26D, "diag_G4_repr_s42")]
done = set(); procs = {}; gpu_busy = set()
# Codex15:36②读取持久化已尝试记录（重启不再发车已尝试tag,防内存attempted重启重复）
_ap = f"{BASE}/t25_t26_attempted_persistent.json"
attempted = set(json.load(open(_ap)).keys()) if os.path.exists(_ap) else set()
while True:
    # 运行中监控正式需求退让 + poll实际rc
    for tag, (p, gpu, d) in list(procs.items()):
        if formal_queue_busy():
            log(f"运行中正式需求→诊断{tag}退让terminate")
            p.terminate(); gpu_busy.discard(gpu); del procs[tag]; attempted.add(tag)
            continue
        rc = p.poll()
        if rc is not None:
            sp = f"{d}/per_seed/{tag}_diag_summary.json"
            sr = json.load(open(sp)).get("stop_reason") if _valid_json(sp) else None
            rc_match = (sr == "non_finite_or_divergence" and rc == 3) or (sr == "max_diag_ep_reached_no_anomaly" and rc == 0)
            if summary_valid(d, tag) and rc_match:
                done.add(tag); log(f"{tag} exit={rc} 摘要+实际rc核验通过→可信终态")
            else:
                attempted.add(tag); log(f"{tag} exit={rc} sr={sr} rc/摘要不符或缺失→needs_review待人工(不自动重跑)")
            gpu_busy.discard(gpu); del procs[tag]
    if formal_queue_busy():
        time.sleep(60); continue
    for script, extra, d, tag in TASKS:
        if tag in done or tag in attempted or tag in procs:
            continue
        if summary_valid(d, tag):
            done.add(tag); log(f"{tag} 已有可信摘要终态,跳过"); continue
        if formal_queue_busy():
            break
        gpu = fresh_free_gpu(exclude=gpu_busy)
        if gpu is None:
            break
        if not disk_ok() or not version_ok():
            continue
        log(f"launch {tag} GPU{gpu}（发车前核卡/磁盘/版本通过,并行）")
        p = subprocess.Popen([PY, f"{S}/{script}"] + extra + ["--gpu", gpu, "--out-dir", d],
                             stdout=open(f"{d}/logs/{tag}.outer.log", "w"), stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
        procs[tag] = (p, gpu, d); gpu_busy.add(gpu); attempted.add(tag)
    if len(done) >= len(TASKS):
        log("t25/t26诊断全可信终态"); break
    if all(t in done or t in attempted for _, _, _, t in TASKS) and not procs:
        log("t25/t26全尝试完毕（done或needs_review）,退出待人工"); break
    time.sleep(30)
log("T25_T26_IDLE_WAITER_V2_DONE")
