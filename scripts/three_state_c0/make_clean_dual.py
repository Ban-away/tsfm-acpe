data = open("/root/autodl-tmp/code/experiments/supplement/clean_runner.py", "rb").read().decode("utf-8")
def rep(old, new, label):
    global data
    assert data.count(old) == 1, (label, data.count(old))
    data = data.replace(old, new)
    print("ok:", label)
# 1. score_set 返回逐通道残差
rep("""def score_set(ts):
    out = []
    with torch.no_grad():
        for x in ts:
            h = pipe.model.encode(context=x.cuda(), group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            out.append(float(((x.cuda() - xh) ** 2).mean().item()))
    return np.nan_to_num(np.array(out))""",
"""def score_set(ts):
    out = []; ch_out = []
    with torch.no_grad():
        for x in ts:
            h = pipe.model.encode(context=x.cuda(), group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            sq = (x.cuda() - xh.reshape(N_S_a, W)) ** 2
            out.append(float(sq.mean().item()))
            ch_out.append(sq.mean(dim=1).cpu().numpy())
    return np.nan_to_num(np.array(out)), np.array(ch_out)""", "score_set")
rep("vs = score_set(val_t)\nscores = score_set(test_t)",
    "vs, vs_ch = score_set(val_t)\nscores, scores_ch = score_set(test_t)", "calls")
# 2. 主评分后加双分支+白化(同口径P95同formula)
rep("result = {",
"""# === 双分支突变检测(同口径: 固定P95, 同统一得分公式, 主评分不变) ===
def _persist(high, k):
    m = np.zeros(high.shape[0], bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): m[i:i+k] = True
    return m
def _consec(pred, k):
    if k==1: return pred
    return np.array([pred[i:i+k].all() for i in range(len(pred)-k+1)]+[False]*(k-1))
_neg = test_labels==0
_ch_thr = np.percentile(scores_ch[_neg], 99, axis=0)
_high = scores_ch > _ch_thr
_sudden = _persist(_high, 2) | (_high.sum(axis=1) >= 3)
_thr95 = np.percentile(vs, PRIMARY_PCT)
_grad3 = _consec(scores > _thr95, 3)
_dual = _grad3 | _sudden
_X0 = scores_ch[_neg]; _mu=_X0.mean(0); _cov=np.cov(_X0.T)+np.eye(_X0.shape[1])*1e-6
_inv=np.linalg.inv(_cov); _diff=scores_ch-_mu
_ms=np.sqrt(np.einsum('ij,jk,ik->i',_diff,_inv,_diff))
_ms_thr=np.percentile(_ms[_neg], PRIMARY_PCT)
_ms_dual=_consec(_ms>_ms_thr,3)|_sudden
def _comp(pred):
    _f1=f1_score(test_labels,pred,zero_division=0); _p=precision_score(test_labels,pred,zero_division=0)
    _fpr=float(np.mean(pred[_neg])) if _neg.sum() else 0
    return {"score":round(float((_f1+pr+auc+_p+(1-_fpr))/5),4),"f1":round(float(_f1),4),"precision":round(float(_p),4),"fpr":round(_fpr,4)}
dualbranch = {"grad_k3":_comp(_grad3), "dual_grad3_sudden":_comp(_dual),
              "mahalanobis_dual":_comp(_ms_dual),
              "auc":round(float(auc),4),"pr_auc":round(float(pr),4),
              "mahal_auc":round(float(roc_auc_score(test_labels,_ms)),4)}
tag = f"clean_{args.dataset}_W{W}_EP{EP}_{'frz' if args.frozen else 'full'}_s{args.seed}"
np.savez(f"{OUT}/{tag}_residuals.npz", scores=scores, scores_ch=scores_ch, y=test_labels, mahal=_ms)
log(f"DUALBRANCH: {dualbranch}")

result = {""", "dualbranch")
# 3. result加入dualbranch字段
rep('"all_thresholds": all_thr, "time": round(time.time() - t0, 1)',
    '"all_thresholds": all_thr, "dualbranch": dualbranch, "time": round(time.time() - t0, 1)', "result_field")
open("/root/autodl-tmp/code/experiments/supplement/clean_runner_dual.py", "w", encoding="utf-8").write(data)
print("clean_runner_dual.py 生成")
