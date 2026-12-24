"""E8 STEELMAN SENSITIVITY: original scheme at 3x main-E8 compute (~24300 optimizer steps).
Identical to e8_train.py in EVERY respect except: output dir e8_sens_1224, tag prefix e8sens,
step_budget_target=24300 (3x8100), families restricted to DS02/DS04. Data (Yseq/e8stats) reused
from e8_1224 prepared files -> data protocol bit-identical to main E8 (same split/healthy windows/
seeds/normalization). Architecture/recipe/final-epoch/residual-mapping/claim/SHA256 unchanged.
Purpose: test whether 3x compute lets the original baseline catch up to E1 joint; if still worse,
strengthens 'improvement from new task/structure, not training budget'. Main E8 evidence untouched.
"""
import os, sys, json, time, random, hashlib, argparse, traceback
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np, torch
from torch import nn
torch.set_num_threads(1)
torch.set_float32_matmul_precision('high'); torch.backends.cudnn.allow_tf32 = True
sys.path.insert(0, '/root/autodl-tmp/code/scripts/three_state_c0')
from ablation_lib import IdentityNorm, UnifiedHead, kl_divergence
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

DYN = '/root/autodl-tmp/dyn_1360226'
DATA = '/root/autodl-tmp/e8_1224'            # reuse prepared Yseq/e8stats (bit-identical data)
OUT = '/root/autodl-tmp/e8_sens_1224'        # independent sensitivity outputs
MODEL = '/root/autodl-tmp/models/amazon/chronos-2'
W = 128; NS = 5; NW = 4; LATENT = 64; DROP = 0.2; BETA = 0.001
BS = 64; LR_ENC = 1e-3; LR_HEAD = 5e-3; WD = 1e-3; GRAD_CLIP = 1.0
RESP = ['Wf', 'T50', 'T30', 'Ps30', 'Nf']; COND = ['alt', 'Mach', 'T2', 'TRA/N1_target']
STEP_BUDGET = 24300

pa = argparse.ArgumentParser()
pa.add_argument('--family', required=True, choices=['DS02', 'DS04'])
pa.add_argument('--seed', type=int, required=True)
pa.add_argument('--gpu', type=str, default='0')
pa.add_argument('--ep', type=int, required=True)
pa.add_argument('--eval-bs', type=int, default=64)
args = pa.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
fam, seed = args.family, args.seed
TAG = f'{fam}.e8sens_{seed}'
os.makedirs(OUT, exist_ok=True)
LOG = open(f'{OUT}/{TAG}.log', 'a', buffering=1)
def log(*s):
    msg = time.strftime('%F %T') + ' ' + ' '.join(str(x) for x in s)
    print(msg, flush=True); LOG.write(msg + '\n')

def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

CLAIM = f'{OUT}/{TAG}.claim'
RESID = f'{OUT}/{TAG}.npy'
def output_verified():
    if not os.path.exists(RESID): return False
    try:
        e = np.load(RESID)
        meta = np.load(f'{DYN}/{fam}.meta.npz')
        return e.shape == (len(meta['info']), 5) and np.isfinite(e).all()
    except Exception:
        return False
if output_verified():
    log('SKIP verified output exists', RESID); sys.exit(0)
try:
    open(CLAIM, 'x').close()
except FileExistsError:
    if output_verified(): log('SKIP verified output exists (claim present)'); sys.exit(0)
    log('CLAIM exists, another worker owns this task; exit'); sys.exit(0)

T_START = time.time()
try:
    ar = np.load(f'{DYN}/{fam}.npz'); U = ar['info']; Xraw = ar['X']
    meta = np.load(f'{DYN}/{fam}.meta.npz')
    st = np.load(f'{DATA}/{fam}.e8stats.npz')
    mx, sx, mw, sw = st['mx'], st['sx'], st['mw'], st['sw']
    assert mx.shape == (5,) and sx.shape == (5,) and mw.shape == (4,) and sw.shape == (4,), 'bad stats shape'
    ym, sy = st['ym'], st['sy']
    Yseq = np.load(f'{DATA}/{fam}.Yseq.npy', mmap_mode='r')
    tr, va, te = [np.flatnonzero(U[:, 0] == i) for i in range(3)]
    ev = np.r_[va, te]
    assert np.array_equal(U[ev], meta['info'])
    assert (U[np.r_[tr, va], 3] == 1).all()
    assert Yseq.shape == (len(U), 5, W)
    cond = ((Xraw.astype('f8').mean(-1) - mw) / sw).astype('f4')
    MX_T = torch.tensor(mx, dtype=torch.float32, device='cuda')
    SX_T = torch.tensor(sx, dtype=torch.float32, device='cuda')
    n_train = len(tr)
    log(fam, 'seed', seed, 'gpu', args.gpu, 'n_train', n_train, 'n_val', len(va), 'n_test', len(te),
        'EP', args.ep, 'SENSITIVITY budget', STEP_BUDGET)

    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); torch.cuda.manual_seed_all(seed)
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map='cuda', local_files_only=True)
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()
    with torch.enable_grad():
        c0 = torch.zeros(NS, W, device='cuda')
        h0 = pipe.model.encode(context=c0, group_ids=torch.zeros(NS, dtype=torch.long, device='cuda'))[0].last_hidden_state
    DM = h0.shape[-1]
    head = UnifiedHead(NS, DM, W, LATENT, NW, DROP, use_film=True, use_vae=True,
                       concat=False, film_mode='full', vae_mode='legacy').cuda()
    HEAD_PARAMS = sum(p.numel() for p in head.parameters())
    ENC_PARAMS = sum(p.numel() for p in pipe.model.parameters())
    FILM_PARAMS = head.film_param_count()
    log('DM', DM, 'head_params', HEAD_PARAMS, 'enc_params', ENC_PARAMS, 'film_params', FILM_PARAMS)
    opt = torch.optim.AdamW([{'params': pipe.model.parameters(), 'lr': LR_ENC},
                             {'params': head.parameters(), 'lr': LR_HEAD}], weight_decay=WD)
    EP = args.ep
    STEPS_PER_EP = int(np.ceil(n_train / BS)); TOTAL_STEPS = EP * STEPS_PER_EP
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

    def batch_ctx(idx):
        y = torch.tensor(Yseq[idx].astype('f4'), device='cuda')
        y = (y - MX_T[None, :, None]) / SX_T[None, :, None]
        c = torch.tensor(cond[idx], device='cuda')
        return y, c

    def forward(y, c):
        B = y.shape[0]
        context = y.reshape(B * NS, W)
        gid = torch.repeat_interleave(torch.arange(B, device='cuda'), NS)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, mu, lv = head(h, c)
        return xh, mu, lv

    loss_curve = []; kl_curve = []; t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(n_train)
        pipe.model.train(); head.train()
        ep_r = ep_kl = 0.0; nb = 0
        for bi in range(0, len(perm), BS):
            idx = tr[perm[bi:bi + BS]]
            y, c = batch_ctx(idx)
            xh, mu, lv = forward(y, c)
            r = nn.functional.l1_loss(xh, y, reduction='none').sum(dim=(1, 2)).mean()
            kl = kl_divergence(mu, lv); loss = r + BETA * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            opt.step()
            ep_r += float(r.item()); ep_kl += float(kl.item()); nb += 1
        sch.step()
        loss_curve.append(ep_r / nb); kl_curve.append(ep_kl / nb)
        if (not torch.isfinite(loss)) or loss.item() > 1e6:
            log('DIVERGED ep', ep + 1, 'loss', float(loss.item()))
            json.dump({'tag': TAG, 'seed': seed, 'converged': False, 'status': 'diverged',
                       'diverged_epoch': ep + 1, 'final_loss': float(loss.item()),
                       'loss_curve': loss_curve, 'kl_curve': kl_curve},
                      open(f'{OUT}/{TAG}.FAILED.json', 'w'), indent=2)
            sys.exit(3)
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f'Ep {ep+1}/{EP} recon={ep_r/nb:.5f} kl={ep_kl/nb:.5f} ({time.time()-t0:.0f}s)')
    TRAIN_SECONDS = time.time() - t0

    pipe.model.eval(); head.eval()
    sx_t = torch.tensor(sx, dtype=torch.float32, device='cuda')
    sy_t = torch.tensor(sy, dtype=torch.float32, device='cuda')
    e_end = np.zeros((len(ev), 5), 'f4'); e_win = np.zeros((len(ev), 5), 'f4')
    orig_score = np.zeros(len(ev), 'f4')
    t_ev = time.time()
    with torch.no_grad():
        for bi in range(0, len(ev), args.eval_bs):
            idx = ev[bi:bi + args.eval_bs]
            y, c = batch_ctx(idx)
            xh, _, _ = forward(y, c)
            diff = y - xh
            ee = (diff[:, :, -1] * sx_t[None, :] / sy_t[None, :]).cpu().numpy()
            ew = (diff.abs().mean(-1) * sx_t[None, :] / sy_t[None, :]).cpu().numpy()
            os_ = (diff ** 2).mean(-1).max(-1).values.cpu().numpy()
            e_end[bi:bi + len(idx)] = ee; e_win[bi:bi + len(idx)] = ew; orig_score[bi:bi + len(idx)] = os_
    assert np.isfinite(e_end).all() and np.isfinite(e_win).all() and np.isfinite(orig_score).all()
    EVAL_SECONDS = time.time() - t_ev

    torch.save({'head': head.state_dict(), 'encoder': pipe.model.state_dict(),
                'epoch': EP, 'seed': seed, 'family': fam}, f'{OUT}/{TAG}.pt.tmp')
    os.replace(f'{OUT}/{TAG}.pt.tmp', f'{OUT}/{TAG}.pt')
    np.save(f'{OUT}/{TAG}.tmp', e_end); os.replace(f'{OUT}/{TAG}.tmp.npy', RESID)
    np.save(f'{OUT}/{TAG}.win.tmp', e_win); os.replace(f'{OUT}/{TAG}.win.tmp.npy', f'{OUT}/{TAG}.win.npy')
    np.save(f'{OUT}/{TAG}.orig.tmp', orig_score); os.replace(f'{OUT}/{TAG}.orig.tmp.npy', f'{OUT}/{TAG}.orig.npy')

    cfg = {'tag': TAG, 'family': fam, 'seed': seed, 'gpu': args.gpu, 'scheme': 'original_chronos2_vae_film_decoder',
           'sensitivity': '3x_main_E8_compute', 'W': W, 'NS': NS, 'NW': NW, 'LATENT': LATENT, 'DROP': DROP, 'BETA': BETA, 'BS': BS,
           'LR_ENC': LR_ENC, 'LR_HEAD': LR_HEAD, 'WD': WD, 'GRAD_CLIP': GRAD_CLIP, 'EP': EP,
           'loss': 'mae', 'kl_weight': BETA, 'film_mode': 'full', 'vae_mode': 'legacy(use_vae=True)',
           'input_norm': 'global_train_strict_stats', 'instance_norm': 'removed(IdentityNorm)',
           'exp': 'finetune', 'final_epoch_weights': True, 'early_stopping': False,
           'resp_channels': RESP, 'cond_channels': COND,
           'n_train': n_train, 'n_val': len(va), 'n_test': len(te),
           'steps_per_ep': STEPS_PER_EP, 'total_steps': TOTAL_STEPS, 'step_budget_target': STEP_BUDGET,
           'step_budget_note': 'steelman sensitivity = 3x main E8 budget (3x8100=24300 optimizer steps); EP=ceil(24300/ceil(n_train/64)); all other protocol bit-identical to main E8',
           'data_source': DATA + ' (Yseq/e8stats reused, bit-identical to main E8)',
           'train_units': sorted(np.unique(U[tr, 1]).astype(int).tolist()),
           'val_units': sorted(np.unique(U[va, 1]).astype(int).tolist()),
           'test_units': sorted(np.unique(U[te, 1]).astype(int).tolist()),
           'head_params': HEAD_PARAMS, 'enc_params': ENC_PARAMS, 'film_params': FILM_PARAMS, 'DM': DM,
           'train_seconds': TRAIN_SECONDS, 'eval_seconds': EVAL_SECONDS,
           'stats_sha256': str(st['stats_sha256']),
           'residual_space': 'E1 normalized-Y ((Y-ym)/sy); e_end=recon residual at 60s judgment point; e_win=window-mean abs recon residual',
           'torch': torch.__version__, 'python': sys.version.split()[0],
           'start': T_START, 'end': time.time()}
    json.dump(cfg, open(f'{OUT}/{TAG}.config.json', 'w'), indent=2)
    json.dump({'tag': TAG, 'converged': True, 'loss_curve': loss_curve, 'kl_curve': kl_curve,
               'total_steps': TOTAL_STEPS, 'steps_per_ep': STEPS_PER_EP,
               'train_seconds': TRAIN_SECONDS, 'eval_seconds': EVAL_SECONDS,
               'val_e_end_mae': float(np.abs(e_end[:len(va)]).mean()),
               'val_orig_score_mean': float(orig_score[:len(va)].mean())},
              open(f'{OUT}/{TAG}.train.json', 'w'), indent=2)
    sums = {}
    for p in [RESID, f'{OUT}/{TAG}.win.npy', f'{OUT}/{TAG}.orig.npy', f'{OUT}/{TAG}.pt',
              f'{OUT}/{TAG}.config.json', f'{OUT}/{TAG}.train.json']:
        sums[os.path.basename(p)] = sha_file(p)
    json.dump(sums, open(f'{OUT}/{TAG}.sha256.json', 'w'), indent=2)
    log('DONE', TAG, 'train_s', round(TRAIN_SECONDS, 1), 'eval_s', round(EVAL_SECONDS, 1),
        'val_mae', round(float(np.abs(e_end[:len(va)]).mean()), 6))
except SystemExit:
    raise
except Exception:
    log('ERROR', traceback.format_exc())
    json.dump({'tag': TAG, 'seed': seed, 'status': 'failed', 'error': traceback.format_exc(),
               'time': time.strftime('%F %T')}, open(f'{OUT}/{TAG}.FAILED.json', 'w'), indent=2)
    sys.exit(1)
finally:
    LOG.close()
