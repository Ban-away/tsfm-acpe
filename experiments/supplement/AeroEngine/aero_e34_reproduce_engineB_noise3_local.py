# -*- coding: utf-8 -*-
"""GasPath E3/E4（服务器版，CPU零训练）"""
import numpy as np, sys, os, json, re
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score
sys.stdout.reconfigure(encoding='utf-8')

BASE = "D:\Development\paper\data\main\AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines"
OUT = r"D:\weixw\Documents\deepseek-harness\default-workspace\aero_results_noise3"
W = 3000

def load_file(fp):
    lines = open(fp).read().strip().split('\n')
    return np.array([[float(x.strip()) for x in l.split(',')] for l in lines[:-1]])

def parse_name(fn):
    m = re.match(r'Test(\w+?)FaultRandTemp(\d)\.txt', fn)
    if m: return m.group(1), f'RandTemp{m.group(2)}'
    m = re.match(r'Train(\w+?)Fault(-?\d+)\.txt', fn)
    if m: return m.group(1), int(m.group(2))
    return None, None

def get_windows(fp):
    arr = load_file(fp)
    return [arr[j*W:(j+1)*W] for j in range(len(arr) // W)]

TRAIN = os.path.join(BASE, 'EngineA', 'FlightTrajectoryForTraining', 'Noise0')
TEST = os.path.join(BASE, 'EngineB', 'FlightTrajectoryForTesting', 'Noise3')

train_data, val_data, test_data = [], [], []
for fn in sorted(os.listdir(TRAIN)):
    state, temp = parse_name(fn)
    if state is None: continue
    label = 0 if state == 'Non' else 1
    for w in get_windows(os.path.join(TRAIN, fn)):
        (val_data if temp == 15 else train_data).append((w, label, temp, fn, state))

for fn in sorted(os.listdir(TEST)):
    state, temp = parse_name(fn)
    if state is None: continue
    label = 0 if state == 'Non' else 1
    arr_full = load_file(os.path.join(TEST, fn))
    t0_est = float(np.median(arr_full[:300, 5]))
    for w in get_windows(os.path.join(TEST, fn)):
        test_data.append((w, label, t0_est, fn, state))

print(f'Train={len(train_data)} Val={len(val_data)} Test={len(test_data)} (anomaly={sum(x[1] for x in test_data)})')
train_temps = sorted(set(t for _, _, t, _, _ in train_data))
test_temps = sorted(set(round(t, 1) for _, _, t, _, _ in test_data))
print(f'训练温度: {train_temps}, 测试估计: {test_temps}')

# 成对列
sample = train_data[0][0]
PAIR_COLS = []
for i in range(1, 28, 2):
    if i + 1 < 29:
        m1, m2 = sample[:, i].mean(), sample[:, i+1].mean()
        r = m2 / m1 if abs(m1) > 1e-6 else float('inf')
        if 0.99 < r < 1.01:
            PAIR_COLS.append((i, i+1))
print(f'成对列: {PAIR_COLS}')

# E3: 机载模型残差
def score_e3(w):
    return float(np.mean([np.abs(w[:, i+1] - w[:, i]).mean() for i, _ in PAIR_COLS]))

# E4: Mahalanobis
train_means = np.array([w[:, 1:].mean(axis=0) for w, _, _, _, _ in train_data])
mu_tr = train_means.mean(axis=0)
C_tr = np.cov(train_means.T) + 1e-6 * np.eye(28)
C_inv = np.linalg.inv(C_tr)

def score_e4(w):
    d = w[:, 1:].mean(axis=0) - mu_tr
    return float(np.sqrt(max(d @ C_inv @ d, 0)))

def evaluate(scorer, arm_name):
    vs = [scorer(w) for w, _, _, _, _ in val_data]
    test_scores = [scorer(w) for w, _, _, _, _ in test_data]
    test_labels = np.array([l for _, l, _, _, _ in test_data])

    val_neg = [s for s, (_, l, _, _, _) in zip(vs, val_data) if l == 0]
    theta = np.percentile(val_neg, 99)
    pred = (np.array(test_scores) > theta).astype(int)

    f1 = f1_score(test_labels, pred, zero_division=0)
    prec = precision_score(test_labels, pred, zero_division=0)
    fpr = float(np.mean(np.array(test_scores)[test_labels == 0] > theta))
    auc = roc_auc_score(test_labels, test_scores)
    pr = average_precision_score(test_labels, test_scores)
    unified = (f1 + pr + auc + prec + (1 - fpr)) / 5

    # 航班级
    file_scores = {}
    for s, (_, l, t, fn, state) in zip(test_scores, test_data):
        if fn not in file_scores:
            file_scores[fn] = {'scores': [], 'label': l, 'temp': t, 'state': state}
        file_scores[fn]['scores'].append(s)
    fs = [np.mean(v['scores']) for v in file_scores.values()]
    fl = [v['label'] for v in file_scores.values()]
    flight_auc = roc_auc_score(fl, fs)
    flight_pr = average_precision_score(fl, fs)

    # 逐温度AUC
    temp_groups = {}
    for s, (_, l, t, fn, _) in zip(test_scores, test_data):
        tk = round(t, 0)
        if tk not in temp_groups:
            temp_groups[tk] = {'s': [], 'l': []}
        temp_groups[tk]['s'].append(s)
        temp_groups[tk]['l'].append(l)
    temp_aucs = {}
    for tk, g in temp_groups.items():
        if len(set(g['l'])) > 1:
            temp_aucs[tk] = round(float(roc_auc_score(g['l'], g['s'])), 4)

    # d_M
    tm, ts = np.mean(train_temps), np.std(train_temps) + 1e-6
    dm = {float(t): round(abs((t - tm) / ts), 2) for t in test_temps}

    # val温度AUC
    val_labels = [l for _, l, _, _, _ in val_data]
    val_scores = [scorer(w) for w, _, _, _, _ in val_data]
    val_auc = roc_auc_score(val_labels, val_scores) if len(set(val_labels)) > 1 else None

    return {
        'experiment': f'GasPath {arm_name} (Noise0, CPU)',
        'arm': arm_name,
        'window_level': {'auc': round(float(auc), 4), 'pr_auc': round(float(pr), 4),
                          'f1': round(float(f1), 4), 'precision': round(float(prec), 4),
                          'fpr': round(fpr, 4), 'unified': round(float(unified), 4)},
        'flight_level': {'auc': round(float(flight_auc), 4), 'pr_auc': round(float(flight_pr), 4)},
        'condition_extrapolation': {
            'train_temps': train_temps, 'test_temps_est': test_temps,
            'dM': dm, 'per_temp_auc': temp_aucs, 'val_temp_auc': round(float(val_auc), 4) if val_auc else None,
        },
        'pair_cols': PAIR_COLS,
        'threshold': float(theta),
        'file_scores': {fn: round(float(np.mean(v['scores'])), 4) for fn, v in file_scores.items()},
    }

print('\n=== E3: 机载模型残差 ===')
r3 = evaluate(score_e3, 'E3_residual')
print(f"Window: AUC={r3['window_level']['auc']}, unified={r3['window_level']['unified']}")
print(f"Flight: AUC={r3['flight_level']['auc']}")
print(f"Per-temp: {r3['condition_extrapolation']['per_temp_auc']}")
print(f"dM: {r3['condition_extrapolation']['dM']}")

print('\n=== E4: Mahalanobis ===')
r4 = evaluate(score_e4, 'E4_mahal')
print(f"Window: AUC={r4['window_level']['auc']}, unified={r4['window_level']['unified']}")
print(f"Flight: AUC={r4['flight_level']['auc']}")
print(f"Per-temp: {r4['condition_extrapolation']['per_temp_auc']}")
print(f"dM: {r4['condition_extrapolation']['dM']}")

os.makedirs(OUT, exist_ok=True)
for name, r in [('aero_f0b_E3_residual.json', r3), ('aero_f0b_E4_mahal.json', r4)]:
    json.dump(r, open(os.path.join(OUT, name), 'w'), indent=2)
    print(f'已归档: {name}')
print('DONE')
