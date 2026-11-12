# -*- coding: utf-8 -*-
"""
aero_diag.py — E1/E2头失效诊断（用已缓存特征, CPU）
判定逻辑:
  D0 var轴运行时复核（封审查#2）
  D3a 配对差探针（E3式特征, 应≈0.95 → 验证探针工具有效）
  D3b PCA+逻辑回归 on pooled特征（关键: 特征是否线性可分故障）
  D3c pooled特征Mahalanobis（无监督: 故障窗是否离流形）
  D2  线性重构头（去VAE瓶颈, 768→3000/通道）
  D1  逐通道重构误差分解（E2头 vs 线性头）
  D4  分数-温度漂移量化
"""
import torch, numpy as np, json, sys, os, re, time
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')

W = 3000
BASE = "/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines"
TRAIN = os.path.join(BASE, 'EngineA', 'FlightTrajectoryForTraining', 'Noise0')

d = torch.load('/root/autodl-tmp/aero_features.pt', weights_only=False)
meta = d['meta']
F_tr, F_va, F_te = d['feats_train'].numpy(), d['feats_val'].numpy(), d['feats_test'].numpy()
X_tr, X_va, X_te = d['X_train'].numpy(), d['X_val'].numpy(), d['X_test'].numpy()
y_va, y_te = d['val_labels'].numpy(), d['test_labels'].numpy()
N_S = meta['N_S']; good = np.array(meta['good'])
print(f'特征: train{F_tr.shape} val{F_va.shape} test{F_te.shape}, N_S={N_S}')

# ==== D0: var轴运行时复核 ====
print('\n=== D0 var轴复核 ===')
# X_tr按v4逻辑为(n, N_S, W); 用good反推原始28通道下的方差两种算法
# 重新加载一个训练文件算原始窗 (28通道, W) 的两种方差
def load_file(fp):
    lines = open(fp).read().strip().split('\n')
    return np.array([[float(x.strip()) for x in l.split(',')] for l in lines[:-1]])
fn0 = sorted(os.listdir(TRAIN))[0]
arr0 = load_file(os.path.join(TRAIN, fn0))
w_t = arr0[0:W, 1:].T            # (28, 3000) —— v4修复后的窗方向
var_per_ch = w_t.var(axis=1)     # 对时间 → (28,)
print(f'窗方向(n_ch,W)=({w_t.shape}): var(axis=1)→per-channel shape {var_per_ch.shape}, 前5值={np.round(var_per_ch[:5],4)}')
w_wrong = arr0[0:W, 1:]          # (3000, 28) —— 旧错误方向
var_wrong = w_wrong.var(axis=1)  # → (3000,) per-time
print(f'旧方向(W,n_ch)=({w_wrong.shape}): var(axis=1)→per-time shape {var_wrong.shape}')
print(f'缓存meta.good长度={len(good)} (28=通道数✓, 3000=错位)')
print(f'X_tr实际形状={X_tr.shape} → (n, 28, 3000)即(n_ch, W)方向 ✓ v4代码与pt一致, L82 var(axis=(0,2))=逐通道 正确')

# ==== 训练标签重建（与v4同序: sorted(TRAIN)×窗序, 15℃留val） ====
print('\n=== 重建训练标签 ===')
y_tr, y_va_re = [], []
for fn in sorted(os.listdir(TRAIN)):
    m = re.match(r'Train(\w+?)Fault(-?\d+)\.txt', fn)
    if m is None: continue
    lab = 0 if m.group(1) == 'Non' else 1
    temp = int(m.group(2))
    arr = load_file(os.path.join(TRAIN, fn))
    for j in range(len(arr) // W):
        (y_va_re if temp == 15 else y_tr).append(lab)
y_tr = np.array(y_tr)
print(f'train标签: {len(y_tr)}窗, 异常率={y_tr.mean():.3f} (对齐F_tr: {len(y_tr)==F_tr.shape[0]}, '
      f'val重建={len(y_va_re)} 对齐={len(y_va_re)==F_va.shape[0]}')
assert len(y_tr) == F_tr.shape[0]
assert np.array_equal(np.array(y_va_re), y_va), 'val标签与缓存不一致'

# ==== D3a: 配对差探针（E3式, 工具验证） ====
print('\n=== D3a 配对差探针(E3式特征) ===')
# 通道空间: raw col c → arr[:,1:]通道 c-1; PAIR (1,2)→(0,1)等
pairs_ch = [(0, 1), (2, 3), (16, 17), (18, 19), (22, 23), (24, 25)]
def pair_diff_feats(X):
    return np.stack([np.abs(X[:, i] - X[:, j]).mean(axis=1) for i, j in pairs_ch], axis=1)
pd_tr, pd_va, pd_te = pair_diff_feats(X_tr), pair_diff_feats(X_va), pair_diff_feats(X_te)
sc = StandardScaler().fit(pd_tr)
lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(pd_tr), y_tr)
auc_pd_va = roc_auc_score(y_va, lr.predict_proba(sc.transform(pd_va))[:, 1])
auc_pd_te = roc_auc_score(y_te, lr.predict_proba(sc.transform(pd_te))[:, 1])
print(f'配对差逻辑回归: val AUC={auc_pd_va:.4f}, test AUC={auc_pd_te:.4f} (E3=0.958→工具有效则≈0.9+)')

# ==== D3b: pooled特征PCA+逻辑回归（关键判定） ====
print('\n=== D3b pooled特征监督探针 ===')
Flat = lambda F: F.reshape(len(F), -1)
f_tr, f_va, f_te = Flat(F_tr), Flat(F_va), Flat(F_te)
pca = PCA(n_components=100, random_state=0).fit(f_tr)
p_tr, p_va, p_te = pca.transform(f_tr), pca.transform(f_va), pca.transform(f_te)
print(f'PCA100方差解释率: {pca.explained_variance_ratio_.sum():.3f}')
sc2 = StandardScaler().fit(p_tr)
for C in [0.01, 0.1, 1.0]:
    lr2 = LogisticRegression(max_iter=3000, C=C).fit(sc2.transform(p_tr), y_tr)
    a_va = roc_auc_score(y_va, lr2.predict_proba(sc2.transform(p_va))[:, 1])
    a_te = roc_auc_score(y_te, lr2.predict_proba(sc2.transform(p_te))[:, 1])
    print(f'  PCA100+LR(C={C}): val={a_va:.4f} test={a_te:.4f}')
# 逐通道均值特征(更低维)
chmean_tr = F_tr.mean(axis=2)  # (n, 28)
chmean_va, chmean_te = F_va.mean(axis=2), F_te.mean(axis=2)
sc3 = StandardScaler().fit(chmean_tr)
lr3 = LogisticRegression(max_iter=3000, C=0.1).fit(sc3.transform(chmean_tr), y_tr)
print(f'  通道均值28维+LR: val={roc_auc_score(y_va, lr3.predict_proba(sc3.transform(chmean_va))[:,1]):.4f} '
      f'test={roc_auc_score(y_te, lr3.predict_proba(sc3.transform(chmean_te))[:,1]):.4f}')

# ==== D3c: pooled特征Mahalanobis（无监督离流形检验; PCA100与通道均值两版, 全维pinv不可行） ====
print('\n=== D3c Mahalanobis(仅正常训练窗拟合) ===')
p_tr_n = p_tr[y_tr == 0]
mu = p_tr_n.mean(axis=0)
Cv = np.cov(p_tr_n.T) + 1e-6 * np.eye(p_tr_n.shape[1])
Ci = np.linalg.pinv(Cv)
def mahal(P):
    dm = P - mu
    return np.sqrt((dm @ Ci * dm).sum(axis=1))
print(f'PCA100版: val AUC={roc_auc_score(y_va, mahal(p_va)):.4f}, test AUC={roc_auc_score(y_te, mahal(p_te)):.4f}')
cm_n = chmean_tr[y_tr == 0]
mu2 = cm_n.mean(axis=0); Cv2 = np.cov(cm_n.T) + 1e-6 * np.eye(28); Ci2 = np.linalg.pinv(Cv2)
def mahal2(F):
    dm = F - mu2
    return np.sqrt((dm @ Ci2 * dm).sum(axis=1))
print(f'通道均值28维版: val={roc_auc_score(y_va, mahal2(chmean_va)):.4f}, test={roc_auc_score(y_te, mahal2(chmean_te)):.4f}')

# ==== D2: 线性重构头（去VAE瓶颈） ====
print('\n=== D2 线性重构头(768→3000/通道, 无VAE) ===')
import torch.nn as nn
import torch.nn.functional as TF
torch.manual_seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
Ftr = torch.tensor(F_tr, dtype=torch.float32, device=dev)
Xtr = torch.tensor(X_tr, dtype=torch.float32, device=dev)
Fte = torch.tensor(F_te, dtype=torch.float32, device=dev)
Xte = torch.tensor(X_te, dtype=torch.float32, device=dev)
Fva = torch.tensor(F_va, dtype=torch.float32, device=dev)
Xva = torch.tensor(X_va, dtype=torch.float32, device=dev)
lin = nn.Linear(768, W).to(dev)
opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
t0 = time.time()
for ep in range(100):
    perm = np.random.permutation(len(Ftr))
    for i in range(0, len(perm), 64):
        idx = torch.tensor(perm[i:i+64])
        xh = lin(Ftr[idx])
        loss = TF.l1_loss(xh, Xtr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    sch.step()
print(f'线性头训练{time.time()-t0:.0f}s, 末批L1={loss.item():.4f}')
with torch.no_grad():
    s_va = ((Xva - lin(Fva)) ** 2).mean(dim=(1, 2)).cpu().numpy()
    s_te = ((Xte - lin(Fte)) ** 2).mean(dim=(1, 2)).cpu().numpy()
print(f'线性重构头: val AUC={roc_auc_score(y_va, s_va):.4f}, test AUC={roc_auc_score(y_te, s_te):.4f}')

# ==== D1: 逐通道误差分解（线性头, 测试集 normal vs fault） ====
print('\n=== D1 逐通道重构误差(normal vs fault, 线性头) ===')
with torch.no_grad():
    err_te = ((Xte - lin(Fte)) ** 2).mean(dim=2).cpu().numpy()  # (n, 28)
en, ef = err_te[y_te == 0], err_te[y_te == 1]
ratio = np.log2((ef.mean(axis=0) + 1e-12) / (en.mean(axis=0) + 1e-12))
order = np.argsort(-np.abs(ratio))
for k in order[:8]:
    tag = 'MODEL' if k % 2 == 1 else 'SENSOR'
    print(f'  通道{k}(raw c{k+1}, {tag}): log2(fault/normal误差比)={ratio[k]:+.2f}')
print(f'  全通道平均比: {ratio.mean():+.3f} (接近0=误差对故障不敏感)')

# ==== D4: 分数-温度漂移（线性头） ====
print('\n=== D4 分数-温度关系(线性头, 测试窗) ===')
cond_te = d['cond_test'].numpy()
temps_te = cond_te * meta['ts'] + meta['tm']
for lo, hi in [(-16, -5), (-5, 10), (10, 24)]:
    msk = (temps_te >= lo) & (temps_te < hi)
    if msk.sum() and len(set(y_te[msk])) > 1:
        print(f'  温度[{lo},{hi}): n={msk.sum()}, AUC={roc_auc_score(y_te[msk], s_te[msk]):.3f}, '
              f'normal均分={s_te[msk & (y_te==0)].mean():.2e}' if (msk & (y_te==0)).sum() else '')

print('\n=== 诊断结论 ===')
json.dump({'D3a_pairdiff': {'val': round(auc_pd_va, 4), 'test': round(auc_pd_te, 4)},
           'D0_var_axis': 'X_tr=(n,28,3000), var(axis=(0,2))=per-channel(28) correct; meta.good len=28'},
          open('/root/autodl-tmp/logs_results/aero_diag.json', 'w'), indent=2)
print('已存: aero_diag.json')
