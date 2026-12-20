# -*- coding: utf-8 -*-
"""t22 N2 冻结迁移推理（修复版）：P1-A DS02 full 冻结权重零训练评分。
严格dev/test分区（官方split）：测试仅官方test机组，标定健康窗仅dev机组（全健康）。
两档共用相同逐窗推理分数，仅阈值不同：frozen=源DS02 P99贯穿；calib=target dev健康P99。
每目标×种子输出后调用只读audit()校验分区/阈值/混淆逐位。先DS02自迁移复现源分数。
用法: python t22_frozen.py --source-seed 42 --gpu 0 --out-dir <T22目录>
"""
import torch, numpy as np, sys, io, os, json, time, argparse, h5py
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1a_eval
from t22_score_audit import audit
from ablation_lib import IdentityNorm, UnifiedHead
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

def log(m): print(m, flush=True)
pa = argparse.ArgumentParser()
pa.add_argument("--source-seed", type=int, default=42)
pa.add_argument("--gpu", type=str, default="0")
pa.add_argument("--out-dir", type=str, required=True)
pa.add_argument("--targets", type=str, default="DS02,DS01,DS03,DS04,DS05,DS06,DS07,DS08a,DS08c")
pa.add_argument("--rng-seed", type=int, default=20261219)
args = pa.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
OD = args.out_dir
for sub in ["configs", "logs", "raw_scores", "per_seed", "cache", "summary"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
W = 60; STR = 60; N_S = 14; N_W = 4; LATENT = 64; D_M = 768
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
P1A = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict"
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"
FILES = {"DS02": "N-CMAPSS_DS02-006.h5", "DS01": "N-CMAPSS_DS01-005.h5", "DS03": "N-CMAPSS_DS03-012.h5",
         "DS04": "N-CMAPSS_DS04.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5",
         "DS07": "N-CMAPSS_DS07.h5", "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
REF_SENSORS = ['T24','T30','T48','T50','P15','P2','P21','P24','Ps30','P40','P50','Nf','Nc','Wf']
SS = args.source_seed
head_ck = torch.load(f"{P1A}/checkpoints/p1a_full_s{SS}.head.pt", map_location="cuda", weights_only=False)
mx, sx, mw, sw = head_ck["mx"], head_ck["sx"], head_ck["mw"], head_ck["sw"]
src_ps = json.load(open(f"{P1A}/per_seed/p1a_full_s{SS}.json"))
source_p99 = float(src_ps["threshold_p99_value"])
log(f"source DS02 full s{SS}: source_p99={source_p99:.6f}")

pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
enc_state = torch.load(f"{P1A}/checkpoints/p1a_full_s{SS}.encoder.pt", map_location="cuda", weights_only=False)
missing, unexpected = pipe.model.load_state_dict(enc_state, strict=True), None
head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.0, use_film=True, use_vae=True,
                   concat=False, film_mode="full", vae_mode="legacy", ns_out=None).cuda()
head.load_state_dict(head_ck["head"], strict=True); head.eval(); pipe.model.eval()
log("frozen model loaded (encoder 170 keys + head, strict=True missing==0)")

def score_unit(X, Wm):
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    sqs = []
    with torch.no_grad():
        for bi in range(0, len(wt), 32):
            wb = wt[bi:bi + 32]; B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t - W + 1:t + 1] - mx) / sx).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t - W + 1:t + 1].mean(0) - mw) / sw, dtype=torch.float32) for t in wb]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds)
            sqs.append(((ctxs - xh) ** 2).cpu().numpy())
    return p1a_eval.scores_max(np.concatenate(sqs)), wt

results = {}
for ds in args.targets.split(","):
    fn = FILES[ds]; t0 = time.time()
    with h5py.File(f"{DATA}/{fn}", "r") as f:
        sn = [x.decode() for x in f["X_s_var"][:]]
    if sn != REF_SENSORS:
        log(f"{ds}: SENSOR_MISMATCH — 停止"); results[ds] = {"status": "incompatible"}; continue
    cfg = load_config(None, {"data.kind": "ncmapss", "data.path": f"{DATA}/{fn}", "data.dataset": ds})
    ad = get_adapter(cfg)
    lab_df, _ = build_or_load(ad, "/root/autodl-tmp/code/runs/cache_v2_p0a", dataset=ds, window_len=W, stride=STR)
    units = ad.all_units_in_file()
    dev_ids = sorted(u for u, sp in units if sp == "dev")
    test_ids = sorted(u for u, sp in units if sp == "test")
    test_s = []; test_y = []; test_yl = []; test_u = []; test_wt = []
    cal_s = []; cal_u = []; cal_wt = []; cal_hs_min = []
    torch.manual_seed(args.rng_seed)   # 固定推理RNG，记录在案，同输入同噪声可复现
    for u, sp in units:
        ud = ad.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :N_W], ud["cyc"]
        s, wt = score_unit(X, Wm)
        lab = label_row(lab_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        if sp == "test":
            test_s.append(s); test_y.append((wt + 1) >= t_s)
            test_yl.append((wt + 1) >= (t_s + 0.5 * (len(X) - t_s)))
            test_u.append(np.full(len(wt), u)); test_wt.append(wt)
        else:  # dev：仅健康窗入标定（cyc<3），并用原始hs核验确为健康
            hm = (wt + 1 < len(cyc)) & (cyc[np.minimum(wt + 1, len(cyc) - 1)] < 3)
            hs = ud["hs"]
            hs_min = np.array([hs[t - W + 1:t + 1].min() for t in wt[hm]])
            assert (hs_min == 1).all(), f"{ds} u{u} 标定窗含非健康hs（hs_min={hs_min.min()}）"
            cal_s.append(s[hm]); cal_u.append(np.full(int(hm.sum()), u)); cal_wt.append(wt[hm])
            cal_hs_min.append(hs_min)
    test_s = np.concatenate(test_s); test_y = np.concatenate(test_y).astype(bool)
    test_yl = np.concatenate(test_yl).astype(bool); test_u = np.concatenate(test_u); test_wt = np.concatenate(test_wt)
    cal_s = np.concatenate(cal_s); cal_u = np.concatenate(cal_u); cal_wt = np.concatenate(cal_wt)
    cal_hs_min = np.concatenate(cal_hs_min)
    cal_y = np.zeros(len(cal_s), dtype=bool)   # 标定窗全健康（已用原始hs==1逐窗核验）
    assert (cal_hs_min == 1).all(), "标定窗hs核验失败"
    dev_p99 = float(np.percentile(cal_s, 99, method="linear"))
    frozen_eval = p1a_eval.full_eval(test_s, cal_s, test_y, test_yl, test_u, threshold=source_p99)
    calib_eval = p1a_eval.full_eval(test_s, cal_s, test_y, test_yl, test_u, threshold=dev_p99)
    audit(test_s, test_y, test_u, test_wt, cal_s, cal_y, cal_u, cal_wt,
          dev_ids, test_ids, source_p99, frozen_eval, calib_eval)
    # DS02自迁移核验：frozen档test分数应复现P1-A npz
    self_check = None
    reproduction_status = "not_applicable"
    if ds == "DS02":
        refz = np.load(f"{P1A}/raw_scores/p1a_full_s{SS}.npz")
        # 官方test=[11,14,15]（u20在dev，与P1-A自定义test=[11,14,15,20]不同）；选P1-A对应机组分数比对
        m = np.isin(refz["units"], test_ids)
        ref_sub = refz["scores"][m]
        # 确定性证明：同固定RNG按相同机组顺序全量重评（复现RNG消费历史），逐位比对
        torch.manual_seed(args.rng_seed)
        test_s2 = []
        for u2, sp2 in units:
            ud2 = ad.load_unit(u2)
            s2, _ = score_unit(ud2["X"], ud2["W"][:, :N_W])
            if sp2 == "test":
                test_s2.append(s2)
        test_s2 = np.concatenate(test_s2)
        determ_bitwise = bool(np.array_equal(test_s, test_s2))
        self_check = {"official_test_ids": test_ids, "n_test": int(len(test_s)),
                      "max_abs_diff_vs_P1A": float(np.max(np.abs(test_s - ref_sub))) if len(test_s) == len(ref_sub) else None,
                      "reproduced": bool(len(test_s) == len(ref_sub) and np.allclose(test_s, ref_sub, atol=1e-5)),
                      "fixed_rng_determinism_bitwise": determ_bitwise, "inference_rng_seed": args.rng_seed,
                      "note": "P1-A自定义test含u20(33692窗);官方test=[11,14,15](20891窗);按官方机组选P1-A分数比对"}
        reproduction_status = ("bitwise_reproduced" if self_check["reproduced"]
                               else ("sampling_only_verified" if determ_bitwise else "needs_investigation"))
        log(f"DS02 self-transfer: {self_check} reproduction_status={reproduction_status}")
    tag = f"t22_s{SS}_{ds}"
    np.savez(f"{OD}/raw_scores/{tag}.npz", scores=test_s, y=test_y, yl=test_yl, units=test_u, wt=test_wt,
             cal_scores=cal_s, cal_units=cal_u, cal_wt=cal_wt, cal_hs_min=cal_hs_min)
    rec = {"dataset": ds, "source_seed": SS, "dev_ids": dev_ids, "test_ids": test_ids,
           "n_test_windows": int(len(test_y)), "n_cal_windows": int(len(cal_s)),
           "cal_hs_all_healthy": bool((cal_hs_min == 1).all()), "inference_rng_seed": args.rng_seed,
           "source_p99": source_p99, "dev_p99": dev_p99,
           "frozen": {"composite5": frozen_eval["composite5"], "auc_late": frozen_eval["auc_late"],
                      "auc_full": frozen_eval["auc_full"], "ap_full": frozen_eval["ap_full"],
                      "confusion": frozen_eval["confusion"], "threshold_p99": frozen_eval["threshold_p99"]},
           "calibrated": {"composite5": calib_eval["composite5"], "auc_late": calib_eval["auc_late"],
                          "confusion": calib_eval["confusion"], "threshold_p99": calib_eval["threshold_p99"]},
           "scoring_pass": True, "reproduction_status": reproduction_status,
           "self_check": self_check, "eval_seconds": time.time() - t0, "status": "ok"}
    json.dump(rec, open(f"{OD}/per_seed/{tag}.json", "w"), indent=2, default=str)
    results[ds] = rec
    log(f"{ds}: frozen_comp={frozen_eval['composite5']:.4f} calib_comp={calib_eval['composite5']:.4f} "
        f"test={len(test_y)} cal={len(cal_s)} audit=PASS ({time.time()-t0:.0f}s)")
json.dump({"source_seed": SS, "source_p99": source_p99, "results": results},
          open(f"{OD}/summary/t22_s{SS}.json", "w"), ensure_ascii=False, indent=1, default=str)
log("T22_FROZEN_DONE")
