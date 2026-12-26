"""a4_verify.py — A4 机制干净对照验证（独立脚本，非 03 同名，独立输出 a4_verify_1226）。

首批 4 臂 × DS02/DS04/HPC/HPTLPT × 42/123/789 = 48 跑，五卡并发：
  A4_random_same_arch : 随机同构 Chronos2 骨干（固定 init seed 456，独立同口径 PCA-32 缓存），
                        读出头与 E8 冠军 A4 完全相同 → 分离预训练效应 vs 架构；
  A4_no_tsfm          : 保留 D 亚 patch + 56 维条件特征，关闭 TSFM 骨干（零点门与 A4 一致保持关闭）；
  A4_de_K             : 去掉非负衰减率 × 历史时距负项（use_asym_kernel=False），其余 A4 相同；
  A4_de_Q             : 5 响应专属查询改共享（use_multi_query=False），其余 A4 相同。

复用不重训：E8 A4_plusDQKS / full_zero_withD、E1 A3_plusDQK、E2 B4_hyper_ssm_attn_chronos2
已有残差，从 gemini_exp_1225 results 只读读取，同协议重评估并与源 unit.csv 逐列核对。

协议与 E8 冠军（e8_champions.py）完全一致：
  PhysicsCrossAttentionHead(in_tsfm_dim=32, d_model=128, n_heads=4, cdyn_dim=56, **A4_CFG)
  train_generic_head: 12ep BS384 lr3e-3 wd1e-3 clip1.0 cosine, L1,
  va_sel=select_val_subset(len(va),1200,42), ev=va+te, num_workers=0 确定性 loader。
修复点：模型构造前 set_seed(seed)（原 03 脚本仅在训练函数内部设种子，初始化不受控）。

去重：skip-if-exists（{fam}.{arm}_s{seed}.unit.csv）+ .claim(O_CREAT|O_EXCL) 互斥。
每进程 OMP/MKL/OPENBLAS=1。保存 config/命令/环境/日志/权重/逐点残差/指标/SHA256。
gemini_exp_1225 code/prepared/cache 只读复用，绝不写入。

用法：
  python a4_verify.py --mode orchestrate          # 五卡并发编排（含复用评估+随机缓存+48跑+汇总）
  python a4_verify.py --mode cache --fam DS02     # 单族随机骨干 PCA 缓存（冒烟可用）
  python a4_verify.py --mode run --fam DS02 --arm A4_de_Q --seed 42   # 单跑（冒烟可用）
  python a4_verify.py --mode reuse                # 仅复用残差同协议重评估
  python a4_verify.py --mode merge                # 仅重建汇总
失败重试：失败 job 的 .claim 自动释放；编排器整体重跑前需手动删除 markers/orchestrator.claim。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# 线程环境变量必须在 numpy/torch 导入前设置
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

OUT = Path("/root/autodl-tmp/a4_verify_1226")
GEMINI = Path("/root/autodl-tmp/gemini_exp_1225")
CODE = GEMINI / "code"
MODELS = Path("/root/autodl-tmp/models")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

FAMS = ["DS02", "DS04", "HPC", "HPTLPT"]
SEEDS = [42, 123, 789]
FAM_SIZE = {"HPTLPT": 4, "HPC": 3, "DS04": 2, "DS02": 1}  # 大子集优先（LPT）
RANDOM_INIT_SEED = 456
PCA_DIM = 32
EPOCHS = 12

# E8 冠军 A4 配置（e8_champions.py A4_CFG 原样）
A4_BASE = dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True,
               use_signed_value=True, use_zero_gate=False)
ARMS = {
    "A4_random_same_arch": dict(cfg=dict(A4_BASE), backbone="random_chronos2"),
    "A4_no_tsfm": dict(cfg=dict(A4_BASE, use_tsfm=False), backbone="none"),
    "A4_de_K": dict(cfg=dict(A4_BASE, use_asym_kernel=False), backbone="chronos2"),
    "A4_de_Q": dict(cfg=dict(A4_BASE, use_multi_query=False), backbone="chronos2"),
}

# 复用残差来源（只读）：method -> (gemini 子目录, 源 method 名)
REUSE_SOURCES = {
    "A4_plusDQKS": ("e8_champions", "A4_plusDQKS"),
    "full_zero_withD": ("e8_champions", "full_zero_withD"),
    "A3_plusDQK": ("e1_attention_physics", "A3_plusDQK"),
    "B4_hyper_ssm_attn_chronos2": ("e2_slow_fast", "B4_hyper_ssm_attn_chronos2"),
}

PROTOCOL = dict(epochs=EPOCHS, batch_size=384, lr=3e-3, weight_decay=1e-3, grad_clip=1.0,
                scheduler="cosine", loss="L1", val_subset_k=1200, val_subset_seed=42,
                eval="va+te", num_workers=0, seed_before_model_init=True,
                head=dict(in_tsfm_dim=32, d_model=128, n_heads=4, n_resp=5, cdyn_dim=56))


def log(msg: str) -> None:
    print(f"[a4_verify {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_of(path: Path) -> str:
    from src.utils.reproducibility import sha256_file
    return sha256_file(path)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def claim_file(path: Path) -> bool:
    """O_CREAT|O_EXCL 互斥 claim；已存在返回 False。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def load_tokens(fam: str, backbone: str):
    """只读加载 PCA 缓存。chronos2 用 gemini 既有缓存；random_chronos2 用本目录独立缓存。"""
    import numpy as np
    if backbone == "none":
        return None, None
    if backbone == "chronos2":
        base = GEMINI / "cache" / fam / "chronos2"
    elif backbone == "random_chronos2":
        base = OUT / "cache" / fam / "random_chronos2"
    else:
        raise ValueError(backbone)
    tok_f, glb_f = base.with_suffix(".tokens.npy"), base.with_suffix(".global.npy")
    if not (tok_f.exists() and glb_f.exists()):
        raise FileNotFoundError(f"PCA 缓存缺失: {tok_f} / {glb_f}")
    return np.load(tok_f, mmap_mode="r"), np.load(glb_f, mmap_mode="r")


# ---------------------------------------------------------------- single run
def mode_run(args) -> int:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from scripts._common import save_run_outputs, select_val_subset, train_generic_head
    from src.data.dataset import GasPathDataset, load_prepared
    from src.models.attention_physics import PhysicsCrossAttentionHead
    from src.utils.reproducibility import set_seed

    fam, arm, seed = args.fam, args.arm, args.seed
    assert fam in FAMS and arm in ARMS and seed in SEEDS
    cfg, backbone = ARMS[arm]["cfg"], ARMS[arm]["backbone"]
    runs = OUT / "runs"
    tag = f"{fam}.{arm}_s{seed}"
    if (runs / f"{tag}.unit.csv").exists():
        log(f"skip {tag} (unit.csv exists)")
        return 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_prepared(GEMINI / "prepared" / fam)
    tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
    ev = np.r_[va, te]
    va_sel = va[select_val_subset(len(va), 1200, 42)]

    tok_all, glb_all = load_tokens(fam, backbone)
    if tok_all is not None:
        tr_ds = GasPathDataset(bundle, tr, tok_all[tr], glb_all[tr])
        va_ds = GasPathDataset(bundle, va_sel, tok_all[va_sel], glb_all[va_sel])
        ev_ds = GasPathDataset(bundle, ev, tok_all[ev], glb_all[ev])
    else:
        tr_ds = GasPathDataset(bundle, tr)
        va_ds = GasPathDataset(bundle, va_sel)
        ev_ds = GasPathDataset(bundle, ev)

    # 修复点：模型构造前固定初始化种子（同条件特征宽度/相近参数量/相同分窗选轮）
    set_seed(seed)
    model = PhysicsCrossAttentionHead(
        in_tsfm_dim=PCA_DIM, d_model=128, n_heads=4, cdyn_dim=bundle.C_dyn.shape[1], **cfg)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"start {tag} backbone={backbone} n_params={n_params} device={device} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}")

    p_ev, _, st, meta = train_generic_head(
        model, tr_ds, va_ds, ev_ds,
        forward_fn=lambda net, b: net(b["D"], b["C_dyn"], b.get("h_tokens")),
        loss_fn=lambda b, out: F.l1_loss(out[0], b["target"]),
        device=device, epochs=EPOCHS, seed=seed,
    )
    meta = dict(meta)
    meta.update(arm=arm, arm_cfg=cfg, backbone=backbone, fam=fam, seed=seed,
                random_init_seed=RANDOM_INIT_SEED if backbone == "random_chronos2" else None,
                pca_dim=PCA_DIM if backbone != "none" else None,
                seed_before_model_init=True, protocol=PROTOCOL,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                argv=sys.argv, cwd=os.getcwd())
    df = save_run_outputs(runs, fam, arm, seed, bundle, p_ev, state_dict=st, extra_meta=meta)
    hashes = {f"{tag}.{ext}": sha256_of(runs / f"{tag}.{ext}")
              for ext in ("res.npy", "pt", "unit.csv")}
    write_json(runs / f"{tag}.run.json", dict(tag=tag, meta=meta, sha256=hashes,
                                             diverged=bool(meta.get("diverged", False))))
    log(f"done {tag} best_epoch={meta.get('best_epoch')} best_val={meta.get('best_val'):.6f} "
        f"diverged={meta.get('diverged')}")
    return 0


# ---------------------------------------------------------------- random cache
def mode_cache(args) -> int:
    import numpy as np
    import torch
    from src.data.dataset import load_prepared
    from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache
    from src.utils.reproducibility import set_seed

    fam = args.fam
    assert fam in FAMS
    base = OUT / "cache" / fam / "random_chronos2"
    tok_f, glb_f = base.with_suffix(".tokens.npy"), base.with_suffix(".global.npy")
    if tok_f.exists() and glb_f.exists():
        log(f"skip cache {fam} (exists)")
        return 0
    claim = OUT / "markers" / f"cache_{fam}.claim"
    if not claim_file(claim):
        log(f"cache {fam} already claimed, exit")
        return 3
    rc = 1
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        bundle = load_prepared(GEMINI / "prepared" / fam)
        # 固定 init 种子 456：适配器内部对 random_chronos2 以 torch.manual_seed(456)
        # 重建同构模型（不加载预训练权重）；此处再显式设一次全套种子以保证一致。
        set_seed(RANDOM_INIT_SEED)
        adapter = UnifiedTSFMAdapter("random_chronos2", MODELS, device=device)
        t0 = time.time()
        tok, glb = fit_pca_and_cache(
            adapter, np.asarray(bundle.U), bundle.tr_idx, base, pca_dim=PCA_DIM, device=device)
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        meta = dict(fam=fam, backbone="random_chronos2", init_seed=RANDOM_INIT_SEED,
                    pca_dim=PCA_DIM, tokens_shape=list(tok.shape), global_shape=list(glb.shape),
                    fit_protocol="与预训练版完全同口径：rng(42)≤4000健康训练窗拟合PCA，全量fp16缓存",
                    elapsed_sec=round(time.time() - t0, 1),
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""), argv=sys.argv)
        write_json(OUT / "cache" / fam / "random_chronos2.meta.json", meta)
        write_json(OUT / "cache" / fam / "random_chronos2.sha256.json",
                   {tok_f.name: sha256_of(tok_f), glb_f.name: sha256_of(glb_f)})
        log(f"cache {fam} done shape={tok.shape} elapsed={meta['elapsed_sec']}s")
        rc = 0
    finally:
        if rc != 0:
            try:
                claim.unlink()  # 失败释放 claim，可重试
            except FileNotFoundError:
                pass
    return rc


# ---------------------------------------------------------------- reuse eval
def mode_reuse(args) -> int:
    import numpy as np
    import pandas as pd
    from scripts._common import save_run_outputs
    from src.data.dataset import load_prepared

    reused = OUT / "reused"
    manifest = []
    for fam in FAMS:
        bundle = load_prepared(GEMINI / "prepared" / fam)
        for method, (subdir, src_method) in REUSE_SOURCES.items():
            for seed in SEEDS:
                tag = f"{fam}.{method}_s{seed}"
                dst_unit = reused / f"{tag}.unit.csv"
                src_res = GEMINI / subdir / f"{fam}.{src_method}_s{seed}.res.npy"
                src_unit = GEMINI / subdir / f"{fam}.{src_method}_s{seed}.unit.csv"
                if dst_unit.exists():
                    log(f"skip reuse {tag}")
                    continue
                if not src_res.exists():
                    raise FileNotFoundError(f"复用残差缺失: {src_res}")
                res = np.load(src_res)
                df = save_run_outputs(reused, fam, method, seed, bundle, None, direct_res_ev=res)
                # 同协议核对：重评估指标应与源 unit.csv 数值一致
                match, max_diff = None, None
                if src_unit.exists():
                    a = pd.read_csv(src_unit).select_dtypes("number")
                    b = pd.read_csv(dst_unit).select_dtypes("number")
                    common = [c for c in a.columns if c in b.columns]
                    av, bv = a[common].to_numpy(float), b[common].to_numpy(float)
                    match = bool(np.allclose(av, bv, rtol=1e-5, atol=1e-8, equal_nan=True))
                    max_diff = float(np.nanmax(np.abs(av - bv))) if av.size else 0.0
                entry = dict(tag=tag, source=str(src_res), source_sha256=sha256_of(src_res),
                             dst_sha256={f"{tag}.{e}": sha256_of(reused / f"{tag}.{e}")
                                         for e in ("res.npy", "unit.csv")},
                             metrics_match_source=match, max_abs_diff=max_diff)
                manifest.append(entry)
                write_json(reused / f"{tag}.reuse.json", entry)
                log(f"reuse {tag} match={match} max_diff={max_diff}")
    write_json(reused / "reuse_manifest.json", manifest)
    bad = [m["tag"] for m in manifest if m["metrics_match_source"] is False]
    log(f"REUSE DONE n={len(manifest)} mismatch={bad}")
    return 2 if bad else 0


# ---------------------------------------------------------------- merge
def mode_merge(args) -> int:
    import pandas as pd
    from src.eval.metrics import aggregate_seed_then_unit

    dfs = []
    for d in (OUT / "runs", OUT / "reused"):
        for f in sorted(d.glob("*.unit.csv")):
            dfs.append(pd.read_csv(f))
    if not dfs:
        log("merge: no unit.csv found")
        return 1
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(OUT / "a4_units.csv", index=False)
    agg = aggregate_seed_then_unit(df_all)
    agg.to_csv(OUT / "a4_summary.csv", index=False)
    cols = ["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100", "by10"]
    cmp_df = agg[cols].sort_values(["family", "method"])
    cmp_df.to_csv(OUT / "a4_compare.csv", index=False)
    # 参数量对照（相近参数量核查）
    params = []
    for f in sorted((OUT / "runs").glob("*.run.json")):
        j = json.load(open(f, encoding="utf-8"))
        params.append(dict(tag=j["tag"], arm=j["meta"]["arm"], n_params=j["meta"]["n_params"]))
    if params:
        pd.DataFrame(params).to_csv(OUT / "a4_nparams.csv", index=False)
    log("merge done:\n" + cmp_df.round(4).to_string(index=False))
    return 0


# ---------------------------------------------------------------- orchestrator
def mode_orchestrate(args) -> int:
    gpus = [g.strip() for g in args.gpus.split(",")]
    wpg = args.workers_per_gpu
    for sub in ("runs", "reused", "cache", "markers", "markers/jobs", "logs", "logs/jobs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    orch_claim = OUT / "markers" / "orchestrator.claim"
    if not claim_file(orch_claim):
        log("orchestrator already claimed, exit (删除 markers/orchestrator.claim 后可重跑)")
        return 0

    from src.utils.reproducibility import write_env_snapshot
    write_env_snapshot(OUT / "env_snapshot.json",
                       extra=dict(mode="orchestrate", argv=sys.argv, gpus=gpus, workers_per_gpu=wpg))
    write_json(OUT / "config.json", dict(arms=ARMS, families=FAMS, seeds=SEEDS, protocol=PROTOCOL,
                                        reuse_sources=REUSE_SOURCES, random_init_seed=RANDOM_INIT_SEED,
                                        pca_dim=PCA_DIM, gemini_root=str(GEMINI), models_root=str(MODELS),
                                        script=str(Path(__file__).resolve()),
                                        launched_at=time.strftime("%Y-%m-%d %H:%M:%S")))

    launch_table = []
    tbl_lock = threading.Lock()
    failures = []
    fail_lock = threading.Lock()
    done_count = {"n": 0}
    t0 = time.time()
    gpu_sems = {g: threading.Semaphore(wpg) for g in gpus}
    gpu_rr = {"i": 0}
    rr_lock = threading.Lock()
    cache_events = {f: threading.Event() for f in FAMS}
    cache_failed = {}
    py = sys.executable
    script = str(Path(__file__).resolve())

    def child_env(gpu: str) -> dict:
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        return env

    def record(kind, tag, gpu, pid, logf, cmd):
        with tbl_lock:
            launch_table.append(dict(kind=kind, tag=tag, gpu=gpu, pid=pid, log=str(logf), cmd=cmd))
            write_json(OUT / "markers" / "launch_report.json", launch_table)

    def spawn(kind, cmd, gpu, logf, timeout):
        with open(logf, "w") as lf:
            p = subprocess.Popen(cmd, cwd=str(OUT), env=child_env(gpu), stdout=lf,
                                 stderr=subprocess.STDOUT)
            record(kind, Path(logf).stem, gpu, p.pid, logf, " ".join(cmd))
            try:
                return p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                return 124

    def cache_job(fam, gpu):
        tag = f"cache_{fam}"
        tok_f = OUT / "cache" / fam / "random_chronos2.tokens.npy"
        glb_f = OUT / "cache" / fam / "random_chronos2.global.npy"
        if tok_f.exists() and glb_f.exists():
            log(f"skip {tag} (exists)")
            cache_events[fam].set()
            return
        cmd = [py, script, "--mode", "cache", "--fam", fam]
        logf = OUT / "logs" / f"{tag}.log"
        with gpu_sems[gpu]:
            rc = spawn("cache", cmd, gpu, logf, args.cache_timeout)
        if rc != 0:
            cache_failed[fam] = rc
            with fail_lock:
                failures.append(dict(job=tag, gpu=gpu, exit=rc, log=str(logf)))
            log(f"cache {fam} FAILED rc={rc}")
        cache_events[fam].set()

    def train_job(fam, arm, seed):
        tag = f"{fam}.{arm}_s{seed}"
        if (OUT / "runs" / f"{tag}.unit.csv").exists():
            return ("skipped_exists", tag)
        if ARMS[arm]["backbone"] == "random_chronos2":
            cache_events[fam].wait(timeout=args.cache_timeout + 900)
            if fam in cache_failed or not (OUT / "cache" / fam / "random_chronos2.tokens.npy").exists():
                with fail_lock:
                    failures.append(dict(job=tag, gpu="-", exit="cache_failed", log=str(OUT / "logs" / f"cache_{fam}.log")))
                return ("cache_failed", tag)
        claim = OUT / "markers" / "jobs" / f"{tag}.claim"
        if not claim_file(claim):
            return ("skipped_claim", tag)
        with rr_lock:
            gpu = gpus[gpu_rr["i"] % len(gpus)]
            gpu_rr["i"] += 1
        cmd = [py, script, "--mode", "run", "--fam", fam, "--arm", arm, "--seed", str(seed)]
        logf = OUT / "logs" / "jobs" / f"{tag}.log"
        with gpu_sems[gpu]:
            rc = spawn("train", cmd, gpu, logf, args.job_timeout)
        with fail_lock:
            done_count["n"] += 1
            if rc != 0:
                failures.append(dict(job=tag, gpu=gpu, exit=rc, log=str(logf)))
                try:
                    claim.unlink()  # 失败释放 claim，重启可重试
                except FileNotFoundError:
                    pass
            if done_count["n"] % 5 == 0 or rc != 0:
                log(f"{done_count['n']}/48 {tag} gpu{gpu} exit={rc} elapsed={round(time.time()-t0)}s")
        return (rc, tag)

    def reuse_job():
        cmd = [py, script, "--mode", "reuse"]
        logf = OUT / "logs" / "reuse.log"
        rc = spawn("reuse", cmd, "", logf, 3600)  # CPU-only（CUDA_VISIBLE_DEVICES=""）
        if rc != 0:
            with fail_lock:
                failures.append(dict(job="reuse", gpu="cpu", exit=rc, log=str(logf)))
        return rc

    total = len(FAMS) * len(ARMS) * len(SEEDS)
    log(f"orchestrate: {total} train jobs, {len(FAMS)} random caches, reuse eval; "
        f"gpus={gpus} workers/gpu={wpg}")

    with cf.ThreadPoolExecutor(max_workers=48) as ex:
        futs = []
        # 1) 随机骨干缓存：大子集优先，固定 GPU 0..3
        for i, fam in enumerate(sorted(FAMS, key=lambda f: -FAM_SIZE[f])):
            futs.append(ex.submit(cache_job, fam, gpus[i % len(gpus)]))
        # 2) 复用残差同协议重评估（CPU）
        futs.append(ex.submit(reuse_job))
        # 3) 训练 job：大子集优先；非随机臂立即发车，随机臂等缓存事件
        jobs = [(f, a, s) for f in FAMS for a in ARMS for s in SEEDS]
        jobs.sort(key=lambda j: (-FAM_SIZE[j[0]], ARMS[j[1]]["backbone"] == "random_chronos2", j[1], j[2]))
        for fam, arm, seed in jobs:
            futs.append(ex.submit(train_job, fam, arm, seed))
        for fu in cf.as_completed(futs):
            try:
                fu.result()
            except Exception as e:  # 单 job 异常不拖垮整个编排
                with fail_lock:
                    failures.append(dict(job="thread_exception", gpu="-", exit=repr(e), log=""))
                log(f"thread exception: {e!r}")

    import pandas as pd
    pd.DataFrame(failures, columns=["job", "gpu", "exit", "log"]).to_csv(
        OUT / "a4_parallel_failed.csv", index=False)
    n_ok = len(list((OUT / "runs").glob("*.unit.csv")))
    n_reuse = len(list((OUT / "reused").glob("*.unit.csv")))
    log(f"ALL DONE elapsed={round(time.time()-t0)}s train_units={n_ok}/48 reuse_units={n_reuse}/48 "
        f"failures={len(failures)}")
    mode_merge(args)
    write_json(OUT / "orchestrate_report.json",
               dict(elapsed_sec=round(time.time() - t0), train_units=n_ok, reuse_units=n_reuse,
                    failures=failures, finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    return 2 if failures else 0


def main() -> None:
    if __name__ == "__main__":
        print("A4 1226 closed: 48 primary + 24 VM + 48 reused. No restart. See markers/verified_final.json.")
        return
    ap = argparse.ArgumentParser(description="A4 机制干净对照验证（独立输出 a4_verify_1226）")
    ap.add_argument("--mode", choices=["orchestrate", "run", "cache", "reuse", "merge"], default="orchestrate")
    ap.add_argument("--fam", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--workers-per-gpu", type=int, default=3)
    ap.add_argument("--job-timeout", type=int, default=5400)
    ap.add_argument("--cache-timeout", type=int, default=7200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fn = dict(orchestrate=mode_orchestrate, run=mode_run, cache=mode_cache,
              reuse=mode_reuse, merge=mode_merge)[args.mode]
    sys.exit(fn(args))


if __name__ == "__main__":
    main()
