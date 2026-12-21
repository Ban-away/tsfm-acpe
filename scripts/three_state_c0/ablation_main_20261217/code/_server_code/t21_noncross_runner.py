# -*- coding: utf-8 -*-
"""T21/T19严格航班隔离首轮runner（独立版,禁覆盖旧T21_N1）。仅seed42。
p0_ncm --noncross-flight（原网格test119起+冻结原train/val再剔跨航班输入窗+wt+1越界/不同航班,统计仅保留训练集）。
CPU预检样本数匹配核定值即启动该项;per-tag原子锁;独立批次清单round1隔离;版本/分区记录。
用法: python t21_noncross_runner.py --dataset DS04 --arm full --gpu 2 --seed 42 --out-dir <T21_noncross_round1>
"""
import os, sys, json, subprocess, hashlib, argparse, time, io
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
pa = argparse.ArgumentParser()
pa.add_argument("--dataset", type=str, required=True)
pa.add_argument("--arm", type=str, required=True, choices=["full", "no"])
pa.add_argument("--gpu", type=str, default="0")
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--out-dir", type=str, required=True)
args = pa.parse_args()
OD = args.out_dir
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
def log(m): print(m, flush=True)
def released(seed, dataset, arm):
    p = f"{OD}/CODEX_RELEASED"
    if not os.path.exists(p):
        return False
    try:
        sc = json.load(open(p, encoding="utf-8"))
    except Exception:
        return False
    _commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    return (sc.get("task") == "t21_noncross" and seed in sc.get("seeds", [])
            and dataset in sc.get("datasets", []) and arm in sc.get("arms", [])
            and (not sc.get("version") or sc["version"] == _commit))   # 版本绑定,错版拒
if args.seed != 42 and not released(args.seed, args.dataset, args.arm):
    log(f"REJECTED seed={args.seed}: 首轮仅42,须CODEX_RELEASED范围放行"); sys.exit(2)
# 核定样本数（原网格+冻结train/val+剔跨航班input+wt1）
EXPECTED = {"DS04": {"full": (2089, 520, 59697), "no": (2089, 520, 59697)},
            "DS07": {"full": (1594, 398, 47484), "no": (1594, 398, 47484)},
            "DS02": {"full": (1710, 427, 33428), "no": (1710, 427, 33428), "cnnae": (1710, 427, 33428)},
            "DS01": {"full": (1532, 382, 45245), "no": (1532, 382, 45245)},
            "DS03": {"full": (2202, 550, 70418), "no": (2202, 550, 70418)},
            "DS05": {"full": (1594, 398, 42371), "no": (1594, 398, 42371)},
            "DS06": {"full": (1594, 398, 41716), "no": (1594, 398, 41716)},
            "DS08a": {"full": (2115, 527, 61663), "no": (2115, 527, 61663)},
            "DS08c": {"full": (2089, 522, 35057), "no": (2089, 522, 35057)}}
tag = f"nc_{args.dataset}_{args.arm}_s{args.seed}"
try:
    os.mkdir(f"{OD}/.lock_{tag}")
except FileExistsError:
    log(f"[{tag}] 锁存在(重入防护),退出"); sys.exit(0)
if os.path.exists(f"{OD}/per_seed/{tag}.FAILED.json"):
    log(f"[{tag}] FAILED终态已存在,非零退出(失败不得静默通过)"); sys.exit(1)
if os.path.exists(f"{OD}/per_seed/{tag}.json"):
    log(f"[{tag}] 收敛终态已存在,跳过"); sys.exit(0)
PY = "/root/miniconda3/bin/python"
NCM = "/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py"
env = dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src", CUDA_VISIBLE_DEVICES=args.gpu)
extra = {"full": [], "no": ["--no-film"]}[args.arm]   # CNN-AE走独立p1a_cnnae入口,非p0_ncm
split_flag = ["--official-split"] if args.dataset in ("DS01", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c") else []
cmd = [PY, NCM, "--exp", "finetune", "--ep", "300", "--dataset", args.dataset,
       "--noncross-flight", "--strict-stats", "--p1a", "--seed", str(args.seed),
       "--tag", tag, "--save-ckpt", "full", "--out-dir", OD] + split_flag + extra
log(f"[{tag}] start {time.strftime('%F %T')} expected={EXPECTED.get(args.dataset, {}).get(args.arm)}")
with open(f"{OD}/logs/{tag}.log", "w") as lf:
    rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
log(f"[{tag}] exit={rc} {time.strftime('%F %T')}")
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
cfgp = f"{OD}/configs/{tag}.json"; psp = f"{OD}/per_seed/{tag}.json"
meta = {"tag": tag, "dataset": args.dataset, "arm": args.arm, "seed": args.seed, "version": commit,
        "noncross_flight": True, "expected_sample_counts": EXPECTED.get(args.dataset, {}).get(args.arm)}
if rc != 0:
    # Codex16:26保留p0_ncm详细FAILED(含loss_curve/kl_curve)不覆盖,外层退出码另存(PROTOCOL.md:77)
    _fp = f"{OD}/per_seed/{tag}.FAILED.json"
    if os.path.exists(_fp):
        json.dump({"tag": tag, "outer_exit_code": rc, "time": time.strftime("%F %T"),
                   "note": "p0_ncm详细FAILED已存在保留不覆盖,此外层退出码另存"},
                  open(f"{OD}/per_seed/{tag}.outer_exit.json", "w"))
    else:
        json.dump({"tag": tag, "exit_code": rc, "status": "failed", "time": time.strftime("%F %T")},
                  open(_fp, "w"))
    meta["status"] = "failed"
else:
    if os.path.exists(cfgp):
        cfg = json.load(open(cfgp))
        meta["config_hash"] = hashlib.sha256(open(cfgp, "rb").read()).hexdigest()
        meta["train_units"] = cfg.get("train_units"); meta["test_units"] = cfg.get("test_units")
        meta["partition_hash"] = hashlib.sha256(json.dumps([cfg.get("train_units"), cfg.get("test_units")]).encode()).hexdigest()
        meta["stats_hash"] = (cfg.get("strict_stats") or {}).get("stats_sha256")
    if os.path.exists(psp):
        ps = json.load(open(psp))
        meta["status"] = "converged" if ps.get("converged") else "diverged"
        meta["composite5"] = (ps.get("p1a_eval") or {}).get("composite5")
        npzp = ps.get("raw_score_path")
        if npzp and os.path.exists(npzp):
            meta["n_windows"] = int(np.load(npzp)["scores"].size)
        # 预检样本数核实（train/val/test对核定值）
        exp = EXPECTED.get(args.dataset, {}).get(args.arm)
        if exp and os.path.exists(cfgp):
            cfg = json.load(open(cfgp))
            got = (cfg.get("train_windows"), cfg.get("val_windows"), meta.get("n_windows"))
            meta["sample_counts_actual"] = got
            meta["sample_counts_match"] = (got == exp)
            if got != exp:
                log(f"[{tag}] 样本数不符 got={got} expected={exp} → FAILED非零退出")
                _fp = f"{OD}/per_seed/{tag}.FAILED.json"
                _sm = {"tag": tag, "status": "failed", "reason": "sample_count_mismatch",
                       "actual": got, "expected": exp, "time": time.strftime("%F %T")}
                if os.path.exists(_fp):
                    json.dump(_sm, open(f"{OD}/per_seed/{tag}.outer_exit.json", "w"))   # 保留已有详细FAILED
                else:
                    json.dump(_sm, open(_fp, "w"))
                meta["status"] = "failed"
                rc = 1
import fcntl
mp = f"{OD}/first42_expected.json"
with open(f"{OD}/.manifest.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    if os.path.exists(mp) and not os.path.exists(f"{OD}/first42_expected.round1.json"):
        import shutil; shutil.copy(mp, f"{OD}/first42_expected.round1.json")
    m = json.load(open(mp)) if os.path.exists(mp) else {"tags": [], "items": {}}
    if tag not in m["tags"]:
        m["tags"].append(tag)
    m["items"][tag] = meta
    json.dump(m, open(mp, "w"), ensure_ascii=False, indent=1)
    fcntl.flock(lk, fcntl.LOCK_UN)
if rc != 0:
    log("T21_NONCROSS_RUNNER_FAILED"); sys.exit(1)
log("T21_NONCROSS_RUNNER_DONE")
