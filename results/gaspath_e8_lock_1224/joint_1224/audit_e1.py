# E1 completeness audit + metric recomputation (CPU only, archives read-only).
# Phase A: inventory / SHA256 / tar consistency / window counts / finiteness / weights.
# Phase B: re-run evaljoint.py, detect.py (AG, NC), combine.py inside a hard-link
#          sandbox (_e1_audit_tmp) with pd.DataFrame.to_csv patched to COMPARE
#          against the archived CSVs instead of writing (same tolerance as verify.py).
# DS02/DS04 full-window 'info' is reconstructed exactly per dyn_1360226/prep.py from
# the flight JSON (the raw-window npz is not archived locally); the reconstruction is
# validated against meta.npz (server-side assert in prefix.load) before use.
import os, sys, json, hashlib, tarfile, runpy, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']
MODES = ['base', 'q', 'c', 'both']
SEEDS = [42, 123, 789]
EXPECT_TR = {'DS02': 12569, 'DS04': 17593, 'HPC': 104625, 'HPTLPT': 108523}
EXPECT_TE = {'DS02': 33258, 'DS04': 59489, 'HPC': 208043, 'HPTLPT': 193327}
results = {'checks': [], 'failed': []}

def check(name, ok, detail=''):
    results['checks'].append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(('PASS' if ok else 'FAIL'), name, detail, flush=True)
    if not ok:
        results['failed'].append(name + (' | ' + detail if detail else ''))

# ---------- Phase A ----------
os.chdir(HERE)
# A1 inventory: 48 weights + 48 test residuals (+24 train residuals for DS02/DS04)
missing = []
for f in FAMS:
    for m in MODES:
        for s in SEEDS:
            for ext in ('.pt', '.npy'):
                p = HERE / (f + '.' + m + '_' + str(s) + ext)
                if not p.exists():
                    missing.append(p.name)
check('A1_inventory_48pt_48npy', not missing, 'missing=' + str(missing))
train_missing = [f for f in ['DS02', 'DS04'] for m in MODES for s in SEEDS
                 if not (HERE / ('train_' + f + '.' + m + '_' + str(s) + '.npy')).exists()]
check('A1_train_residuals_DS02_DS04', not train_missing, str(train_missing))
leftovers = [p.name for p in HERE.iterdir() if '.claim' in p.name or '.tmp' in p.name]
check('A1_no_claim_tmp_leftovers', not leftovers, str(leftovers))

# A2 SHA256 of the five archives + every tar member byte-identical to local file
for k in FAMS + ['results']:
    p = HERE / (k + '.tgz')
    ok = hashlib.sha256(p.read_bytes()).hexdigest() == (HERE / (k + '.tgz.sha256')).read_text().strip()
    bad = []
    claim_in_tar = []
    with tarfile.open(p) as a:
        for t in a:
            if '.claim' in t.name or '.tmp' in t.name:
                claim_in_tar.append(t.name)
            if not (t.isfile() and Path(t.name).name == t.name):
                bad.append(t.name + ':not_plain_file'); continue
            data = a.extractfile(t).read()
            lp = HERE / t.name
            if not lp.exists():
                bad.append(t.name + ':missing_local')
            elif lp.read_bytes() != data:
                bad.append(t.name + ':byte_mismatch')
    check('A2_sha256_' + k, ok)
    check('A2_tar_consistency_' + k, not bad, str(bad[:10]))
    check('A2_no_claim_in_tar_' + k, not claim_in_tar, str(claim_in_tar))

# A3 window counts: reconstruct per-flight window counts from flight JSON (prep.py rule)
meta = {}
full_info = {}
for f in FAMS:
    lab = json.load(open(ROOT / 'dyn_1360226' / (f + '.json')))
    lab2 = json.load(open(ROOT / 'role_pilot_0040422' / (f + '.json')))
    check('A3_labels_json_identical_' + f, lab == lab2)
    rows = []
    cnt = {0: 0, 1: 0, 2: 0}
    units = {0: set(), 1: set(), 2: set()}
    for sp in ['dev', 'test']:
        for part, split, u, c, b, n, hs, ph, elapsed in lab:
            if split != sp:
                continue
            ends = np.arange(b + 127, b + n, 60)
            cnt[part] += len(ends)
            units[part].add(u)
            rows.extend([part, u, c, hs, elapsed, j - b] for j in ends)
    info = np.array(rows)
    full_info[f] = info
    m = np.load(ROOT / 'dyn_1360226' / (f + '.meta.npz'))
    meta[f] = m
    mu = m['info']
    check('A3_train_windows_' + f, cnt[0] == EXPECT_TR[f], f'json={cnt[0]} expect={EXPECT_TR[f]}')
    check('A3_test_windows_' + f, cnt[2] == EXPECT_TE[f], f'json={cnt[2]} expect={EXPECT_TE[f]}')
    check('A3_meta_va_te_' + f, len(mu) == cnt[1] + cnt[2] and (mu[:, 0] == 1).sum() == cnt[1]
          and (mu[:, 0] == 2).sum() == cnt[2], f'meta={len(mu)} va={cnt[1]} te={cnt[2]}')
    check('A3_va_all_healthy_' + f, bool((mu[mu[:, 0] == 1, 3] == 1).all()))
    check('A3_train_all_healthy_' + f, bool((info[info[:, 0] == 0, 3] == 1).all()))
    # server-side assert (prefix.load): full info[va+te] == meta info, in file order.
    # (AGTF30 JSONs interleave val flights among train flights within 'dev'; that is
    #  faithful to prep.py iteration order and irrelevant to correctness because the
    #  va+te subsequence equality below is the authoritative server-side check.)
    parts = info[:, 0]
    grouped = bool((np.diff(parts) >= 0).all())
    check('A3_reconstruction_matches_meta_' + f, np.array_equal(info[parts != 0], mu),
          'part_blocks_grouped=' + str(grouped))
    # unit split disjointness
    check('A3_units_disjoint_' + f, not (units[0] & units[1]) and not (units[0] & units[2])
          and not (units[1] & units[2]),
          f'train={sorted(units[0])} val={sorted(units[1])} test={sorted(units[2])}')
    # residual shapes
    nte = cnt[1] + cnt[2]
    shp_bad = []
    for mm in MODES:
        for s in SEEDS:
            e = np.load(HERE / (f + '.' + mm + '_' + str(s) + '.npy'))
            if e.shape != (nte, 5):
                shp_bad.append(f'{f}.{mm}_{s}:{e.shape}')
    check('A3_residual_shapes_' + f, not shp_bad, f'expect=({nte},5) ' + str(shp_bad))
    if f in ('DS02', 'DS04'):
        shp_bad = []
        for mm in MODES:
            for s in SEEDS:
                e = np.load(HERE / ('train_' + f + '.' + mm + '_' + str(s) + '.npy'))
                if e.shape != (cnt[0], 5):
                    shp_bad.append(f'train_{f}.{mm}_{s}:{e.shape}')
        check('A3_train_residual_shapes_' + f, not shp_bad, f'expect=({cnt[0]},5) ' + str(shp_bad))
        tr_len = len(full_info[f])
        for k in ('env', 'sensor'):
            z = np.load(HERE / (f + '.' + k + '.npz'))
            check('A3_' + k + '_len_' + f, z['e'].shape[0] == tr_len, f"{z['e'].shape} vs {tr_len}")
        t = np.load(HERE / (f + '.truth.npy'))
        check('A3_truth_len_' + f, len(t) == tr_len, f'{t.shape} vs {tr_len}')

# A3 logs: 'start f seed n' lines and cache 'ready' totals and replay deltas
starts = {}
for lg in sorted(HERE.glob('run*.log')) + sorted(HERE.glob('split*.log')):
    for mm in re.finditer(r'start (\w+) (\d+) (\d+)', lg.read_text(encoding='utf-8', errors='replace')):
        starts.setdefault((mm.group(1), int(mm.group(2))), set()).add(int(mm.group(3)))
ok = all(starts.get((f, s)) == {EXPECT_TR[f]} for f in FAMS for s in SEEDS)
check('A3_log_start_window_counts', ok, str({k: sorted(v) for k, v in starts.items()}))
cache_ok = True
for lg, f in zip(sorted(HERE.glob('cache*.log')), FAMS):
    mm = re.search(r'(\w+) (\d+) ready', lg.read_text(encoding='utf-8', errors='replace'))
    total = EXPECT_TR[f] + len(meta[f]['info'])
    cache_ok &= mm is not None and mm.group(1) == f and int(mm.group(2)) == total
check('A3_cache_ready_totals', cache_ok)
replay = []
for lg in ['recover02.log', 'recover04.log']:
    replay += [float(x) for x in re.findall(r'replay ([\d.eE+-]+)', (HERE / lg).read_text(encoding='utf-8', errors='replace'))]
check('A3_replay_deltas_zero', len(replay) == 24 and max(replay) < 1e-6, f'n={len(replay)} max={max(replay) if replay else None}')

# A4 finiteness of every npy/npz in joint_1224 and every .pt weight tensor
bad = []
for p in sorted(HERE.glob('*.npy')):
    a = np.load(p)
    if not np.isfinite(a).all():
        bad.append(p.name)
for p in sorted(HERE.glob('*.npz')):
    z = np.load(p)
    for k in z.files:
        if not np.isfinite(z[k]).all():
            bad.append(p.name + ':' + k)
check('A4_npy_npz_finite', not bad, str(bad))
bad = []
pt_summary = {}
for f in FAMS:
    for mm in MODES:
        for s in SEEDS:
            tag = f + '.' + mm + '_' + str(s)
            d = torch.load(HERE / (tag + '.pt'), map_location='cpu', weights_only=True)
            w = d['weights']
            if not all(torch.isfinite(v).all() for v in w.values()):
                bad.append(tag + ':nonfinite')
            if not (1 <= d['epoch'] <= 8) or not np.isfinite(d['val']):
                bad.append(tag + ':epoch/val')
            pt_summary[tag] = {'epoch': int(d['epoch']), 'val': float(d['val']),
                               'n_params': int(sum(v.numel() for v in w.values()))}
check('A4_pt_weights_finite_epoch_val', not bad, str(bad))
results['pt_summary'] = pt_summary

# ---------- Phase B: recomputation sandbox ----------
SANDBOX = ROOT / '_e1_audit_tmp'
if SANDBOX.exists():
    raise SystemExit('sandbox already exists: ' + str(SANDBOX))
for d in ['joint_1224', 'dyn_1360226', 'role_pilot_0040422', 'verify_4330039', 'stage5_1224']:
    (SANDBOX / d).mkdir(parents=True)

def link(src, dst):
    os.link(src, dst)

for p in HERE.glob('*.npy'):
    link(p, SANDBOX / 'joint_1224' / p.name)
for f in ['DS02', 'DS04']:
    for k in ('env', 'sensor'):
        link(HERE / (f + '.' + k + '.npz'), SANDBOX / 'joint_1224' / (f + '.' + k + '.npz'))
for name in ['trace.csv', 'evaljoint.py', 'detect.py', 'combine.py', 'measures.py']:
    link(HERE / name, SANDBOX / 'joint_1224' / name)
for f in FAMS:
    link(ROOT / 'dyn_1360226' / (f + '.meta.npz'), SANDBOX / 'dyn_1360226' / (f + '.meta.npz'))
    link(ROOT / 'dyn_1360226' / (f + '.json'), SANDBOX / 'dyn_1360226' / (f + '.json'))
    link(ROOT / 'role_pilot_0040422' / (f + '.json'), SANDBOX / 'role_pilot_0040422' / (f + '.json'))
    link(ROOT / 'verify_4330039' / (f + '.range.npz'), SANDBOX / 'verify_4330039' / (f + '.range.npz'))
    link(ROOT / 'verify_4330039' / (f + '.jointReg.npy'), SANDBOX / 'verify_4330039' / (f + '.jointReg.npy'))
    for mm in ('full-zero', 'full-scale'):
        for s in SEEDS:
            n = f + '.' + mm + '_' + str(s) + '.npy'
            link(ROOT / 'stage5_1224' / n, SANDBOX / 'stage5_1224' / n)
# reconstructed full-window info (validated above against meta.npz)
for f in ['DS02', 'DS04']:
    np.savez(SANDBOX / 'dyn_1360226' / (f + '.npz'), info=full_info[f])

os.chdir(SANDBOX / 'joint_1224')
compared = []

def check_csv(self, path, *args, **kw):
    a = self.reset_index() if kw.get('index', True) else self.reset_index(drop=True)
    b = pd.read_csv(HERE / Path(path).name)
    pd.testing.assert_frame_equal(a, b, rtol=1e-6, atol=1e-8, check_dtype=False)
    compared.append(Path(path).name)
    print('RECOMPUTED-MATCH', Path(path).name, len(a), 'rows', flush=True)

pd.DataFrame.to_csv = check_csv
for cmd in ['evaljoint.py final DS02 DS04 HPC HPTLPT',
            'detect.py AG HPC HPTLPT',
            'detect.py NC DS02 DS04',
            'combine.py']:
    sys.argv = cmd.split()
    label = sys.argv[1] if len(sys.argv) > 1 else Path(sys.argv[0]).stem
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
        check('B_recompute_' + label, True, cmd)
    except Exception as ex:
        check('B_recompute_' + label, False, f'{cmd} -> {type(ex).__name__}: {ex}')
expected_csvs = ['final_unit.csv', 'final.csv', 'AGunit.csv', 'AG.csv', 'NCunit.csv', 'NC.csv', 'combination.csv']
check('B_all_csvs_compared', sorted(compared) == sorted(expected_csvs), str(compared))
results['recomputed_csvs'] = compared

os.chdir(HERE)
(HERE / 'E1_audit_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding='utf-8')
print('AUDIT DONE. failed =', len(results['failed']))
for x in results['failed']:
    print('  FAILED:', x)