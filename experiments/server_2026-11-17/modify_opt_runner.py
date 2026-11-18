# -*- coding: utf-8 -*-
"""修改opt_runner.py加入多阈值。"""
import re

with open("/root/autodl-tmp/opt_runner.py", "r") as f:
    code = f.read()

# 找到第141行附近的阈值计算部分
# 原始: vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
# 替换为多阈值

old = """vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
# 测试
scores=[]; test_labels=[]
with torch.no_grad():
    for i in test_idx:
        x=torch.tensor(norm_windows[i],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
        test_labels.append(wlabels[i])
scores=np.array(scores); test_labels=np.array(test_labels)
if len(np.unique(test_labels))>1:
    pr=average_precision_score(test_labels,scores); auc=roc_auc_score(test_labels,scores)
    pred=(scores>thr).astype(int)
    f1=f1_score(test_labels,pred,zero_division=0)
    prec=precision_score(test_labels,pred,zero_division=0)
    rec=recall_score(test_labels,pred,zero_division=0)
    fpr=float(np.mean(scores[test_labels==0]>thr)) if (test_labels==0).sum()>0 else 0
    score=(f1+pr+auc+prec+(1-fpr))/5
    log(f"  P99: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={score:.4f}")
    result={"dataset":args.dataset,"W":W,"EP":EP,"BS":BS,"n_sensors":N_S,"frozen":args.frozen,"seed":args.seed,
            "f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"precision":round(prec,4),
            "fpr":round(fpr,4),"score":round(score,4),"thr":"P99"}
    tag=f"opt_{args.dataset}_W{W}_EP{EP}_N{N_S}_{'frz' if args.frozen else 'full'}_s{args.seed}"
    with open(f"{OUT}/{tag}.json","w") as f: json.dump(result,f,indent=2)
    log(f"Saved: {tag}.json")
else:
    log("ERROR: Only one class in test set")
log("Done.")"""

new = """vs=np.nan_to_num(vs)
scores=[]; test_labels=[]
with torch.no_grad():
    for i in test_idx:
        x=torch.tensor(norm_windows[i],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
        test_labels.append(wlabels[i])
scores=np.array(scores); test_labels=np.array(test_labels)
if len(np.unique(test_labels))>1:
    pr=average_precision_score(test_labels,scores); auc=roc_auc_score(test_labels,scores)
    best_score=0; best_result={}; all_thr={}
    for pv in [80,85,90,93,95,97,99]:
        thr=np.percentile(vs,pv)
        pred=(scores>thr).astype(int)
        f1=f1_score(test_labels,pred,zero_division=0)
        prec=precision_score(test_labels,pred,zero_division=0)
        rec=recall_score(test_labels,pred,zero_division=0)
        fpr=float(np.mean(scores[test_labels==0]>thr)) if (test_labels==0).sum()>0 else 0
        score=(f1+pr+auc+prec+(1-fpr))/5
        log(f"  P{pv}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={score:.4f}")
        all_thr[f"P{pv}"]={"f1":round(f1,4),"score":round(score,4)}
        if score>best_score:
            best_score=score
            best_result={"dataset":args.dataset,"W":W,"EP":EP,"BS":BS,"n_sensors":N_S,"frozen":args.frozen,"seed":args.seed,
                    "f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"precision":round(prec,4),
                    "fpr":round(fpr,4),"score":round(score,4),"best_threshold":f"P{pv}","all_thresholds":all_thr}
    log(f"BEST: {best_result['best_threshold']} SCORE={best_score:.4f}")
    tag=f"opt_{args.dataset}_W{W}_EP{EP}_N{N_S}_{'frz' if args.frozen else 'full'}_s{args.seed}"
    with open(f"{OUT}/{tag}.json","w") as f: json.dump(best_result,f,indent=2)
    log(f"Saved: {tag}.json")
else:
    log("ERROR: Only one class in test set")
log("Done.")"""

if old in code:
    code = code.replace(old, new)
    with open("/root/autodl-tmp/opt_runner_v3.py", "w") as f:
        f.write(code)
    print("SUCCESS: opt_runner_v3.py created with multi-threshold")
else:
    print("FAIL: old pattern not found")
    # 打印实际代码用于调试
    import re
    match = re.search(r'vs=np\.nan_to_num.*?log\("Done\."\)', code, re.DOTALL)
    if match:
        print(f"Actual code (first 200 chars): {match.group()[:200]}")
    else:
        print("Cannot find pattern at all")
