# -*- coding: utf-8 -*-
with open("/root/autodl-tmp/opt_runner.py") as f:
    code = f.read()

old = "pred=(scores>thr).astype(int); f1=f1_score(labels,pred,zero_division=0)"
idx = code.find(old)
if idx < 0:
    print("NOT FOUND")
else:
    # 找到这段代码的结尾（Saved行）
    end = code.find("log(f\"Saved: opt_{tag}.json\")", idx)
    if end < 0:
        print("END NOT FOUND")
    else:
        end = end + len("log(f\"Saved: opt_{tag}.json\")")
        old_block = code[idx:end]
        print(f"Found block: {len(old_block)} chars")
        
        new_block = """best_score=0; best_result={}; all_thr={}
for pv in [80,85,90,93,95,97,99]:
    thr=np.percentile(vs,pv)
    pred=(scores>thr).astype(int); f1=f1_score(labels,pred,zero_division=0)
    rec=recall_score(labels,pred,zero_division=0); prec=precision_score(labels,pred,zero_division=0)
    fpr=float(np.mean(scores[labels==0]>thr)) if (labels==0).sum()>0 else 0
    score=(f1+pr+auc+prec+(1-fpr))/5
    log(f"  P{pv}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={score:.4f}")
    all_thr[f"P{pv}"]={"f1":round(f1,4),"score":round(score,4)}
    if score>best_score:
        best_score=score
        best_result={"dataset":args.dataset,"W":W,"EP":EP,"BS":BS,"n_sensors":N_S,"frozen":args.frozen,"seed":args.seed,
                "f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"precision":round(prec,4),
                "fpr":round(fpr,4),"score":round(score,4),"best_threshold":f"P{pv}","all_thresholds":all_thr,
                "time":round(time.time()-t0,1)}
log(f"BEST: {best_result['best_threshold']} SCORE={best_score:.4f}")
tag=f"{args.dataset}_W{W}_EP{EP}_N{N_S}_{'frz' if args.frozen else 'full'}_s{args.seed}"
with open(f"{OUT}/opt_{tag}.json","w") as f: json.dump(best_result,f,indent=2)
log(f"Saved: opt_{tag}.json")"""
        
        # 替换 thr=np.nan_to_num(vs); thr=np.percentile(vs,99) -> vs=np.nan_to_num(vs)
        code = code.replace("vs=np.nan_to_num(vs); thr=np.percentile(vs,99)", "vs=np.nan_to_num(vs)")
        # 替换结果块
        code = code[:idx] + new_block + code[end:]
        with open("/root/autodl-tmp/opt_runner_v3.py", "w") as f:
            f.write(code)
        print("SUCCESS")
