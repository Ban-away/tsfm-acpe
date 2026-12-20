# -*- coding: utf-8 -*-
"""t21 N1 runner（首种子硬门控·Codex修复版）。
复用p0_ncm --official-split --strict-stats --p1a --save-ckpt full。
硬约束：仅seed42；CODEX_RELEASED须含明确放行消息(非空)才允许其余种子。
子进程非零→FAILED标志+非零退出，不写AWAITING；AWAITING仅由外层verify_first42全验通过写。
first42_expected.json事前冻结tags列表(DS04/07×full/no-mod seed42)，缺项拒绝。
用法: python t21_runner.py --seed 42 --datasets DS04,DS07 --out-dir <T21_N1> --gpu 0
"""
import os, sys, json, subprocess, hashlib, argparse, time, io
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
pa = argparse.ArgumentParser()
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--datasets", type=str, default="DS04,DS07")
pa.add_argument("--out-dir", type=str, required=True)
pa.add_argument("--gpu", type=str, default="0")
pa.add_argument("--arm", type=str, default="", choices=["", "full", "no"])
pa.add_argument("--no-manifest-reset", action="store_true")
args = pa.parse_args()
OD = args.out_dir
os.makedirs(f"{OD}/logs", exist_ok=True)
os.makedirs(f"{OD}/per_seed", exist_ok=True)
os.makedirs(f"{OD}/configs", exist_ok=True)

def _current_commit():
    return subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
def _official_partition_hash(dataset):
    import h5py
    fn = {"DS04": "N-CMAPSS_DS04.h5", "DS07": "N-CMAPSS_DS07.h5", "DS01": "N-CMAPSS_DS01-005.h5",
          "DS03": "N-CMAPSS_DS03-012.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5",
          "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}.get(dataset)
    if not fn:
        return None
    with h5py.File(f"/root/autodl-tmp/data/N-CMAPSS/data_set/{fn}", "r") as f:
        dev = sorted(np.unique(f["A_dev"][:, 0]).astype(int).tolist())
        test = sorted(np.unique(f["A_test"][:, 0]).astype(int).tolist())
    return hashlib.sha256(json.dumps([dev, test]).encode()).hexdigest()

def released(seed, dataset, arm):
    # CODEX_RELEASED须结构化范围限定（task/seeds/datasets/arms/version/partition_hash），非任意非空
    # 放行前实际校验版本/分区错配即拒（非事后写meta）
    p = f"{OD}/CODEX_RELEASED"
    if not os.path.exists(p):
        return False
    try:
        sc = json.load(open(p, encoding="utf-8"))
    except Exception:
        return False
    if sc.get("task") != "t21":
        return False
    if seed not in sc.get("seeds", []):
        return False
    if dataset not in sc.get("datasets", []):
        return False
    if arm not in sc.get("arms", []):
        return False
    if sc.get("version") and sc["version"] != _current_commit():
        return False   # 版本错配放行前拒
    ph = sc.get("partition_hash", {})
    if isinstance(ph, dict) and dataset in ph:
        if ph[dataset] != _official_partition_hash(dataset):
            return False   # 分区错配放行前拒
    return True

def release_exists_for_seed(seed):
    p = f"{OD}/CODEX_RELEASED"
    if not os.path.exists(p):
        return False
    try:
        sc = json.load(open(p, encoding="utf-8"))
    except Exception:
        return False
    return sc.get("task") == "t21" and seed in sc.get("seeds", [])

# 硬门控：拒非42（除非按范围明确放行）
if args.seed != 42 and not release_exists_for_seed(args.seed):
    print(f"REJECTED seed={args.seed}: 首种子硬门控仅允许42；须CODEX_RELEASED按task/seeds/datasets/arms范围明确放行+captain reassign", flush=True)
    sys.exit(2)
if os.path.exists(f"{OD}/AWAITING_CODEX_RELEASE") and not release_exists_for_seed(args.seed):
    print("AWAITING_CODEX_RELEASE已存在且未明确放行，拒绝启动", flush=True)
    sys.exit(2)

ARMS = {"full": [], "no": ["--no-film"]}
if args.arm:
    ARMS = {args.arm: ARMS[args.arm]}
DS_LIST = args.datasets.split(",")
# 事前冻结tags清单（首轮seed42）；--no-manifest-reset保留已冻结清单（4卡并行各更新单项）
EXPECTED_TAGS = [f"t21_{ds}_{arm}_s{args.seed}" for ds in DS_LIST for arm in ARMS]
mp = f"{OD}/first42_expected.json"
if args.no_manifest_reset and os.path.exists(mp):
    manifest = json.load(open(mp))
else:
    manifest = {"tags": EXPECTED_TAGS, "seed": args.seed, "datasets": DS_LIST,
                "frozen_at": time.strftime("%F %T"), "items": {}}
    json.dump(manifest, open(mp, "w"), ensure_ascii=False, indent=1)

NCM = "/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py"
PY = "/root/miniconda3/bin/python"
env = dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src", CUDA_VISIBLE_DEVICES=args.gpu)
fail = False
for ds in DS_LIST:
    for arm, extra in ARMS.items():
        tag = f"t21_{ds}_{arm}_s{args.seed}"
        if os.path.exists(f"{OD}/per_seed/{tag}.json"):
            print(f"[{tag}] skip converged-terminal", flush=True)
        elif os.path.exists(f"{OD}/per_seed/{tag}.FAILED.json"):
            print(f"[{tag}] skip FAILED-terminal", flush=True)
        else:
            if args.seed != 42 and not released(args.seed, ds, arm):
                print(f"[{tag}] REJECTED 未获CODEX范围放行(task/seeds/datasets/arms)", flush=True)
                fail = True; continue
            try:
                os.mkdir(f"{OD}/.lock_{tag}")   # per-tag原子锁防同tag重入
            except FileExistsError:
                print(f"[{tag}] skip 锁存在（重入防护）", flush=True); continue
            cmd = [PY, NCM, "--exp", "finetune", "--ep", "300", "--dataset", ds, "--official-split",
                   "--strict-stats", "--p1a", "--seed", str(args.seed), "--tag", tag,
                   "--save-ckpt", "full", "--out-dir", OD] + extra
            print(f"[{tag}] start {time.strftime('%F %T')}", flush=True)
            with open(f"{OD}/logs/{tag}.log", "w") as lf:
                rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            print(f"[{tag}] exit={rc} {time.strftime('%F %T')}", flush=True)
            if rc != 0:
                json.dump({"tag": tag, "exit_code": rc, "status": "failed",
                           "time": time.strftime("%F %T")}, open(f"{OD}/per_seed/{tag}.FAILED.json", "w"))
                fail = True
        # 清单元数据（对齐真实config/partition/status/units/n_windows/版本）
        cfgp = f"{OD}/configs/{tag}.json"; psp = f"{OD}/per_seed/{tag}.json"
        commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        meta = {"tag": tag, "dataset": ds, "arm": arm, "seed": args.seed, "version": commit}
        if os.path.exists(cfgp):
            cfg = json.load(open(cfgp))
            meta["config_hash"] = hashlib.sha256(open(cfgp, "rb").read()).hexdigest()
            meta["train_units"] = cfg.get("train_units"); meta["test_units"] = cfg.get("test_units")
            meta["partition_hash"] = hashlib.sha256(json.dumps([cfg.get("train_units"), cfg.get("test_units")]).encode()).hexdigest()
            meta["stats_hash"] = (cfg.get("strict_stats") or {}).get("stats_sha256")
            meta["n_train_windows"] = cfg.get("train_windows"); meta["n_val_windows"] = cfg.get("val_windows")
        if os.path.exists(psp):
            ps = json.load(open(psp))
            meta["n_windows"] = ps.get("test_windows")
            meta["status"] = "converged" if ps.get("converged") else "diverged"
            meta["composite5"] = (ps.get("p1a_eval") or {}).get("composite5")
        elif os.path.exists(f"{OD}/per_seed/{tag}.FAILED.json"):
            meta["status"] = "failed"
        else:
            meta["status"] = "missing"
        # n_windows权威=真实NPZ scores长度（非仅per_seed字段）
        npzp = (ps.get("raw_score_path") if os.path.exists(psp) else None)
        if npzp and os.path.exists(npzp):
            try:
                meta["n_windows"] = int(np.load(npzp)["scores"].size)
            except Exception:
                pass
        import fcntl
        with open(f"{OD}/.manifest.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            # 独立批次清单roundN隔离（防后续批次覆盖首轮）
            if os.path.exists(mp) and not os.path.exists(f"{OD}/first42_expected.round1.json"):
                import shutil
                shutil.copy(mp, f"{OD}/first42_expected.round1.json")
            m = json.load(open(mp)) if os.path.exists(mp) else manifest
            m["items"][tag] = meta
            json.dump(m, open(mp, "w"), ensure_ascii=False, indent=1)
            fcntl.flock(lk, fcntl.LOCK_UN)

if fail:
    print("T21_RUNNER_FAILED — 子进程非零，不写AWAITING（须修复+外层verify）", flush=True)
    sys.exit(1)
# 不写AWAITING：仅外层verify_first42全验通过才写
print("T21_RUNNER_DONE — 首轮运行完成，待外层verify_first42验收写AWAITING", flush=True)
