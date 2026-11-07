# -*- coding: utf-8 -*-
"""
高级统计图表生成（真实数据 + bootstrap置信区间）
fig53 Gardner-Altman估计图(消融配对效应量+bootstrap CI)
fig54 森林图(C0 vs 各基线效应量+95%CI)
fig55 ROC+PR带bootstrap置信带
fig56 Raincloud图(9种子分布)
fig57 ECDF分数分离+阈值
fig58 指标相关性聚类热图(带显著性)
fig59 联合分布图(F1-FPR scatter+KDE边际)
fig60 2D阈值-分数类型landscape热图
fig61 传感器聚类热图
fig62 配对种子slopegraph
"""
import json, os, sys, io, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, roc_auc_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
np.random.seed(42)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei","SimHei","DejaVu Sans"],
    "axes.unicode_minus": False, "figure.dpi":150, "savefig.dpi":300,
    "savefig.bbox":"tight", "axes.facecolor":"white", "figure.facecolor":"white",
    "axes.grid":True, "grid.alpha":0.25, "grid.linestyle":"-", "grid.linewidth":0.5,
    "axes.linewidth":0.8, "xtick.direction":"out", "ytick.direction":"out",
})
C = {"chronos":"#1565C0","moirai":"#EF6C00","moment":"#C62828","dl":"#2E7D32",
     "trad":"#757575","highlight":"#AD1457","cross":"#00838F","p0":"#6A1B9A",
     "good":"#2E7D32","bad":"#C62828"}

DATA = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据"
FIG = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\图表"
CAT = "14_高级统计图表"
os.makedirs(os.path.join(FIG, CAT), exist_ok=True)

def save(fig, name):
    p = os.path.join(FIG, CAT, name)
    fig.savefig(p); plt.close(fig); print(f"  [OK] {CAT}/{name}")

def boot_ci(data, stat_fn=np.mean, n=5000, alpha=0.05):
    data = np.asarray(data)
    boots = np.array([stat_fn(np.random.choice(data, len(data), replace=True)) for _ in range(n)])
    return np.percentile(boots, [100*alpha/2, 100*(1-alpha/2)])

# 加载数据
with open(os.path.join(DATA,"seed_results_9seeds.json"),encoding="utf-8") as f: seeds9 = json.load(f)
with open(os.path.join(DATA,"ablation_multiseed_5seeds.json"),encoding="utf-8") as f: ms5 = json.load(f)
with open(os.path.join(DATA,"all_experiment_data.json"),encoding="utf-8") as f: ALL = json.load(f)
npz = np.load(os.path.join(DATA,"sq_analysis_data.npz"), allow_pickle=True)

SEEDS = [42,123,456,789,999]

# ============================================================
# fig53 Gardner-Altman 估计图 (配对消融效应量 + bootstrap CI)
# ============================================================
print("fig53 Gardner-Altman...")
pairs = [("full","noVAE","VAE贡献"), ("full","noRecon","重构贡献")]
fig, axes = plt.subplots(1, 2, figsize=(13,5.5))
for ax,(a,b,label) in zip(axes, pairs):
    va = np.array([ms5[f"{a}_seed{s}"]["best_composite_5"] for s in SEEDS])
    vb = np.array([ms5[f"{b}_seed{s}"]["best_composite_5"] for s in SEEDS])
    diff = va - vb
    mean_diff = diff.mean()
    ci = boot_ci(diff, np.mean, 5000)
    # 左: 配对数据
    for i,(x,y) in enumerate(zip(va,vb)):
        ax.plot([0,1],[x,y],'-o',color='lightgray',lw=1,ms=4,zorder=1)
    ax.scatter(np.zeros(5)+np.random.uniform(-.04,.04,5), va, s=60, color=C["chronos"], zorder=3, label=a, edgecolor='k')
    ax.scatter(np.ones(5)+np.random.uniform(-.04,.04,5), vb, s=60, color=C["moirai"], zorder=3, label=b, edgecolor='k')
    ax.plot([0,1],[va.mean(),vb.mean()],'-',color='k',lw=2,zorder=2)
    ax.set_xticks([0,1]); ax.set_xticklabels([a,b]); ax.set_ylabel("综合得分")
    ax.set_title(f"{label}: 均值差={mean_diff:+.4f}\nbootstrap 95%CI [{ci[0]:+.4f},{ci[1]:+.4f}]", fontsize=11)
    ax.legend(fontsize=9, loc='lower left')
    # CI标注
    ax.annotate("", xy=(1.35, vb.mean()), xytext=(1.35, va.mean()),
                arrowprops=dict(arrowstyle='<->', color=C["bad"], lw=2))
    ax.text(1.42, (va.mean()+vb.mean())/2, f"Δ={mean_diff:+.3f}\nCI[{ci[0]:+.3f},{ci[1]:+.3f}]",
            fontsize=9, color=C["bad"], va='center')
    ax.set_xlim(-0.5, 2.2)
plt.suptitle("Gardner-Altman 估计图：消融配对效应量（5种子配对, bootstrap 95%CI）", fontsize=14, y=1.02)
save(fig, "fig53_gardner_altman_ablation.png")

# ============================================================
# fig54 森林图 (C0 vs 基线, 效应量+95%CI)
# ============================================================
print("fig54 森林图...")
c0_comps = np.array([v["composite"] for v in seeds9.values()])
baselines = {"KNN":0.656,"LOF":0.636,"IQR":0.546,"z-score":0.537,"IForest":0.534,"OCSVM":0.532,
             "CNN-AE":0.696,"LSTM-VAE":0.550,"LSTM-AE":0.543,"MLP-AE":0.533,
             "Moirai":0.829,"MOMENT":0.710}
fig, ax = plt.subplots(figsize=(10,7))
ypos = np.arange(len(baselines))[::-1]
for y,(name,bval) in zip(ypos, baselines.items()):
    diff = c0_comps - bval
    md = diff.mean(); ci = boot_ci(diff, np.mean, 5000)
    color = C["trad"] if name in ["KNN","LOF","IQR","z-score","IForest","OCSVM"] else C["dl"] if name in ["CNN-AE","LSTM-VAE","LSTM-AE","MLP-AE"] else C["moirai"]
    ax.errorbar(md, y, xerr=[[md-ci[0]],[ci[1]-md]], fmt='o', color=color, ms=8, capsize=5, lw=2, zorder=3)
    ax.text(md+0.02, y, f"{md:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]", va='center', fontsize=8)
ax.axvline(0, color='k', ls='--', lw=1)
ax.set_yticks(ypos); ax.set_yticklabels(list(baselines.keys()))
ax.set_xlabel("效应量: C0综合得分 − 基线 (95% bootstrap CI)")
ax.set_title("森林图：C0(9种子) vs 各基线效应量\n(CI不跨0 = 显著优于基线)", fontsize=13)
ax.set_xlim(-0.1, 0.45)
save(fig, "fig54_forest_plot_baselines.png")

# ============================================================
# fig55 ROC + PR 带bootstrap置信带
# ============================================================
print("fig55 ROC/PR置信带...")
sc = npz['test_scores_max']; y = npz['test_y']; yl = npz['test_yl']
def roc_band(ytrue, score, n=500):
    mean_fpr = np.linspace(0,1,100); tprs=[]; aucs=[]
    for _ in range(n):
        idx = np.random.choice(len(ytrue), len(ytrue), replace=True)
        fpr,tpr,_ = roc_curve(ytrue[idx], score[idx])
        if len(fpr)<3: continue
        tprs.append(np.interp(mean_fpr, fpr, tpr)); aucs.append(auc(fpr,tpr))
    tprs=np.array(tprs); 
    return mean_fpr, tprs.mean(0), np.percentile(tprs,2.5,axis=0), np.percentile(tprs,97.5,axis=0), np.mean(aucs), np.percentile(aucs,[2.5,97.5])
fig, axes = plt.subplots(1,2, figsize=(14,6))
for ax, ytrue, ttl in [(axes[0], y, "ROC (full退化段)"), (axes[1], yl, "ROC (late退化段)")]:
    mf, mt, lo, hi, ma, mci = roc_band(ytrue, sc, 300)
    ax.plot(mf, mt, color=C["chronos"], lw=2.5, label=f"mean AUC={ma:.4f}")
    ax.fill_between(mf, lo, hi, color=C["chronos"], alpha=0.2, label=f"95%CI [{mci[0]:.3f},{mci[1]:.3f}]")
    ax.plot([0,1],[0,1],'--',color='gray',lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(ttl); ax.legend(fontsize=9, loc='lower right')
plt.suptitle("ROC曲线 + bootstrap 95%置信带（300次重采样）", fontsize=14, y=1.02)
save(fig, "fig55_roc_bootstrap_band.png")

# ============================================================
# fig56 Raincloud 图 (9种子)
# ============================================================
print("fig56 Raincloud...")
metrics = ["composite","f1","auc_late"]
fig, axes = plt.subplots(1,3, figsize=(15,5))
for ax, m in zip(axes, metrics):
    vals = np.array([v[m] for v in seeds9.values()])
    # cloud (KDE)
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(vals); xs = np.linspace(vals.min()-0.01, vals.max()+0.01, 200)
    ax.fill_between(xs, kde(xs), alpha=0.3, color=C["chronos"])
    ax.plot(xs, kde(xs), color=C["chronos"], lw=1)
    # rain (jitter points)
    ax.scatter(np.random.uniform(-0.35,-0.05,9), vals, s=45, color=C["highlight"], edgecolor='k', zorder=3)
    # box (half)
    q1,q2,q3 = np.percentile(vals,[25,50,75])
    ax.add_patch(plt.Rectangle((0.05,q1),0.3,q3-q1,facecolor=C["chronos"],alpha=0.5,edgecolor='k'))
    ax.plot([0.05,0.35],[q2,q2],color='k',lw=2)
    ax.set_title(f"{m}\nμ={vals.mean():.4f} σ={vals.std(ddof=1):.4f}", fontsize=11)
    ax.set_yticks([]); ax.set_xticks([])
plt.suptitle("Raincloud 图：C0 9种子分布（KDE云 + 原始点雨 + 半箱线）", fontsize=14, y=1.03)
save(fig, "fig56_raincloud_seeds.png")

# ============================================================
# fig57 ECDF 分数分离 + 阈值
# ============================================================
print("fig57 ECDF...")
healthy = sc[~y]; anomaly = sc[y]
fig, ax = plt.subplots(figsize=(9,6))
for arr,lab,col in [(healthy,"健康",C["cross"]),(anomaly,"异常",C["highlight"])]:
    s = np.sort(arr); ecdf = np.arange(1,len(s)+1)/len(s)
    ax.step(s, ecdf, where='post', color=col, lw=2, label=lab)
thr = np.percentile(npz['val_scores_max'],99)
ax.axvline(thr, color='red', ls='--', lw=2, label=f"P99阈值={thr:.4f}")
ax.set_xscale('log'); ax.set_xlabel("异常分数(log)"); ax.set_ylabel("ECDF")
ax.set_title("经验累积分布(ECDF)：健康vs异常分离度\n(两曲线垂直距离=KS统计量)", fontsize=13)
ks = stats.ks_2samp(healthy, anomaly)
ax.text(0.05,0.95,f"KS={ks.statistic:.3f}, p={ks.pvalue:.2e}",transform=ax.transAxes,fontsize=10,
        bbox=dict(facecolor='wheat',alpha=0.6), va='top')
ax.legend(fontsize=10)
save(fig, "fig57_ecdf_separation.png")

# ============================================================
# fig58 指标相关性聚类热图 (带显著性)
# ============================================================
print("fig58 相关性热图...")
c0full = ALL["chronos_universal_gpu2_full.json"]["combo_mae_lr5e-3"]["all_scores"]
cols = ["auc_late","auc_full","f1","prec","rec","acc","fpr","fnr"]
M = np.array([[c0full[k][c] for c in cols] for k in c0full if isinstance(c0full[k],dict) and "f1" in c0full[k]])
corr = np.corrcoef(M.T)
pmat = np.zeros_like(corr)
for i in range(len(cols)):
    for j in range(len(cols)):
        if i!=j: pmat[i,j] = stats.pearsonr(M[:,i],M[:,j])[1]
# 聚类
dist = pdist(corr, 'correlation'); Z = linkage(dist, 'average')
order = dendrogram(Z, no_plot=True)['leaves']
corr_o = corr[np.ix_(order,order)]; p_o = pmat[np.ix_(order,order)]
labels_o = [cols[i] for i in order]
fig, ax = plt.subplots(figsize=(9,8))
im = ax.imshow(corr_o, cmap='RdBu_r', vmin=-1, vmax=1)
for i in range(len(labels_o)):
    for j in range(len(labels_o)):
        sig = "***" if p_o[i,j]<0.001 else "**" if p_o[i,j]<0.01 else "*" if p_o[i,j]<0.05 else ""
        ax.text(j,i,f"{corr_o[i,j]:.2f}{sig}",ha='center',va='center',fontsize=8,
                color='white' if abs(corr_o[i,j])>0.6 else 'black')
ax.set_xticks(range(len(labels_o))); ax.set_xticklabels(labels_o, rotation=45, ha='right')
ax.set_yticks(range(len(labels_o))); ax.set_yticklabels(labels_o)
plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("指标相关性聚类热图（*p<.05 **p<.01 ***p<.001）\nrec与fnr完全负相关→综合得分去冗余依据", fontsize=12)
save(fig, "fig58_correlation_cluster_heatmap.png")

# ============================================================
# fig59 联合分布图 (F1-FPR scatter + KDE边际)
# ============================================================
print("fig59 联合分布...")
pts = []
for cfg in ["full","noVAE","noRecon"]:
    for s in SEEDS:
        m = ms5[f"{cfg}_seed{s}"]["best_metrics_5"]
        pts.append((m["fpr"], m["f1"], cfg))
for k,v in seeds9.items():
    pts.append((v["fpr"], v["f1"], "C0seed"))
fig = plt.figure(figsize=(9,9))
gs = fig.add_gridspec(2,2,width_ratios=[4,1],height_ratios=[1,4],hspace=0.05,wspace=0.05)
ax_main = fig.add_subplot(gs[1,0]); ax_top = fig.add_subplot(gs[0,0],sharex=ax_main); ax_right = fig.add_subplot(gs[1,1],sharey=ax_main)
colors = {"full":C["chronos"],"noVAE":C["moirai"],"noRecon":C["cross"],"C0seed":C["highlight"]}
for cfg in colors:
    sub = [p for p in pts if p[2]==cfg]
    ax_main.scatter([p[0] for p in sub],[p[1] for p in sub],s=70,color=colors[cfg],edgecolor='k',label=cfg,alpha=0.85)
    from scipy.stats import gaussian_kde
    if len(sub)>2:
        xk = gaussian_kde([p[0] for p in sub]); yk = gaussian_kde([p[1] for p in sub])
        xx = np.linspace(min(p[0] for p in pts),max(p[0] for p in pts),100)
        yy = np.linspace(min(p[1] for p in pts),max(p[1] for p in pts),100)
        ax_top.plot(xx, xk(xx), color=colors[cfg], lw=1.5); ax_top.fill_between(xx,xk(xx),alpha=0.3,color=colors[cfg])
        ax_right.plot(yk(yy), yy, color=colors[cfg], lw=1.5); ax_right.fill_betweenx(yy,yk(yy),alpha=0.3,color=colors[cfg])
ax_main.set_xlabel("FPR"); ax_main.set_ylabel("F1"); ax_main.legend(fontsize=9)
ax_main.annotate("最优方向", xy=(0.06,0.9), xytext=(0.2,0.75), arrowprops=dict(arrowstyle='->',color='green',lw=2), color='green', fontsize=10)
plt.setp(ax_top.get_xticklabels(),visible=False); plt.setp(ax_right.get_yticklabels(),visible=False)
ax_top.set_title("联合分布：F1-FPR + KDE边际密度", fontsize=13)
save(fig, "fig59_joint_f1_fpr.png")

# ============================================================
# fig60 2D landscape 热图 (分数类型×阈值→composite)
# ============================================================
print("fig60 landscape...")
score_names = ["max","mean","top3","latehalf"]; pcts=[85,90,93,95,97,99]
grid = np.full((4,6), np.nan)
for k,v in c0full.items():
    if isinstance(v,dict) and "composite_5" in v:
        sn = v.get("score"); th = v.get("threshold","").replace("P","")
        if sn in score_names and th.isdigit():
            grid[score_names.index(sn), pcts.index(int(th))] = v["composite_5"]
fig, ax = plt.subplots(figsize=(9,6))
im = ax.imshow(grid, cmap='viridis', aspect='auto')
for i in range(4):
    for j in range(6):
        if not np.isnan(grid[i,j]):
            ax.text(j,i,f"{grid[i,j]:.3f}",ha='center',va='center',fontsize=9,
                    color='white' if grid[i,j]<grid[np.isfinite(grid)].mean() else 'black')
ax.set_xticks(range(6)); ax.set_xticklabels([f"P{p}" for p in pcts])
ax.set_yticks(range(4)); ax.set_yticklabels(score_names)
ax.set_xlabel("阈值百分位"); ax.set_ylabel("分数类型")
plt.colorbar(im, ax=ax, label="综合得分(5指标)")
ax.set_title("2D选择landscape：分数类型×阈值→综合得分\n(最优点=max×P99, 验证固定max的合理性)", fontsize=12)
save(fig, "fig60_landscape_heatmap.png")

# ============================================================
# fig61 传感器聚类热图
# ============================================================
print("fig61 传感器热图...")
sq = npz['test_sq_sensor']; names = list(npz['sensor_names'])
feat = []
for s in range(sq.shape[1]):
    al = roc_auc_score(yl, sq[:,s]); af = roc_auc_score(y, sq[:,s])
    mh = sq[~y,s].mean(); ma = sq[y,s].mean()
    feat.append([al, af, np.log10(ma/mh+1e-9), np.log10(mh+1e-9)])
feat = np.array(feat)
Z = linkage(pdist(feat),'ward'); order = dendrogram(Z,no_plot=True)['leaves']
fig, ax = plt.subplots(figsize=(8,8))
im = ax.imshow(feat[order], cmap='magma', aspect='auto')
ax.set_yticks(range(len(order))); ax.set_yticklabels([names[i] for i in order], fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(["AUC_late","AUC_full","log(异常/健康)","log(健康基线)"], rotation=30, ha='right')
for i in range(len(order)):
    for j in range(4):
        ax.text(j,i,f"{feat[order[i],j]:.2f}",ha='center',va='center',fontsize=7,color='white')
plt.colorbar(im, ax=ax, shrink=0.7)
ax.set_title("传感器特征聚类热图(Ward层次聚类)\n识别对退化最敏感的传感器组", fontsize=12)
save(fig, "fig61_sensor_cluster_heatmap.png")

# ============================================================
# fig62 配对种子 slopegraph
# ============================================================
print("fig62 slopegraph...")
fig, ax = plt.subplots(figsize=(9,6))
xc = {0:"full",1:"noVAE",2:"noRecon"}
cols = [C["chronos"],C["moirai"],C["cross"]]
for s in SEEDS:
    vals = [ms5[f"{c}_seed{s}"]["best_composite_5"] for c in ["full","noVAE","noRecon"]]
    ax.plot([0,1,2], vals, '-o', color='lightgray', lw=1, ms=5, zorder=1)
for i,c in enumerate(["full","noVAE","noRecon"]):
    means = [ms5[f"{c}_seed{s}"]["best_composite_5"] for s in SEEDS]
    ax.scatter([i]*5, means, s=80, color=cols[i], edgecolor='k', zorder=3, label=c)
    ax.scatter([i], [np.mean(means)], s=250, marker='D', color=cols[i], edgecolor='k', zorder=4)
ax.set_xticks([0,1,2]); ax.set_xticklabels(["full","noVAE","noRecon"])
ax.set_ylabel("综合得分"); ax.set_title("配对种子slopegraph：每个种子在3配置间的轨迹\n(灰线=单种子, 菱形=均值)", fontsize=12)
ax.legend(fontsize=10)
save(fig, "fig62_paired_slopegraph.png")

print("\n高级统计图表完成: fig53-fig62 (10张)")
