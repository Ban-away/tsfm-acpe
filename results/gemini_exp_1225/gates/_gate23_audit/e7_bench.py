"""e7_bench.py — E7完整教师（119M编码器+头）vs学生 CPU延迟实测，填补归档头对头~2×测量缺口。CPU-only。"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
OUT = Path('/root/autodl-tmp/gemini_exp_1225'); AUD = OUT/'_gate23_audit'
sys.path.insert(0, str(OUT/'code'))
from src.data.dataset import load_prepared
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.distillation import LightweightStudentSSM
from src.models.tsfm_backbones import UnifiedTSFMAdapter
torch.set_num_threads(8)
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:6.1f}s]', *a, flush=True)

fam = 'DS02'; B = 64; NW = 3; NI = 20
b = load_prepared(OUT/'prepared'/fam)
ev = np.r_[b.va_idx, b.te_idx]
u_s = torch.tensor(np.asarray(b.U[ev[:B]]), dtype=torch.float32)
c_s = torch.tensor(np.asarray(b.C_dyn[ev[:B]]), dtype=torch.float32)
d_s = torch.tensor(np.asarray(b.D[ev[:B]]), dtype=torch.float32)
tok = np.load(OUT/'cache'/fam/'chronos2.tokens.npy', mmap_mode='r')
glb = np.load(OUT/'cache'/fam/'chronos2.global.npy', mmap_mode='r')
ht = torch.tensor(np.asarray(tok[ev[:B]]), dtype=torch.float32)
hg = torch.tensor(np.asarray(glb[ev[:B]]), dtype=torch.float32)

def timeit(fn, nw=NW, ni=NI):
    for _ in range(nw): fn()
    t0 = time.perf_counter()
    for _ in range(ni): fn()
    return (time.perf_counter()-t0)*1000.0/ni/B  # ms/window

# student
student = LightweightStudentSSM(n_states=24, cdyn_dim=b.C_dyn.shape[1], teacher_state_dim=32).eval()
ck_s = OUT/'e7_distillation'/f'{fam}.student_with_kd_f100_s42.pt'
student.load_state_dict(torch.load(ck_s, map_location='cpu', weights_only=False)['weights'])
with torch.no_grad():
    st_ms = timeit(lambda: student(u_s, c_s))
st_params = sum(p.numel() for p in student.parameters())
log('student ms/win', st_ms, 'params', st_params)

# teacher head (PCA32 tokens)
teacher = SlowFastPhysicsTSFM(tsfm_global_dim=32, tsfm_token_dim=32, n_states=32, cdyn_dim=b.C_dyn.shape[1],
                              fusion_mode='hypernet', use_phys_attn=True, use_hetero=True).eval()
ck_t = OUT/'e2_slow_fast'/f'{fam}.B5_flagship_BAD_chronos2_s42.pt'
teacher.load_state_dict(torch.load(ck_t, map_location='cpu', weights_only=False)['weights'])
with torch.no_grad():
    th_ms = timeit(lambda: teacher(u_s, d_s, c_s, ht, hg))
th_params = sum(p.numel() for p in teacher.parameters())
log('teacher head ms/win', th_ms, 'params', th_params)

# full encoder (119M chronos2)
adapter = UnifiedTSFMAdapter('chronos2', OUT/'models' if (OUT/'models').exists() else Path('/root/autodl-tmp/models'), device='cpu')
enc_params = sum(p.numel() for p in adapter.parameters())
with torch.no_grad():
    enc_ms = timeit(lambda: adapter.encode(u_s), nw=2, ni=10)
log('encoder ms/win', enc_ms, 'params', enc_params)
full_ms = enc_ms + th_ms  # PCA projection negligible
res = dict(family=fam, batch=B, device='cpu', n_iters=NI,
           student_ms_per_win=st_ms, student_params=st_params,
           teacher_head_ms_per_win=th_ms, teacher_head_params=th_params,
           encoder_ms_per_win=enc_ms, encoder_params=enc_params,
           teacher_full_ms_per_win=full_ms,
           head_only_speedup=th_ms/st_ms, full_teacher_speedup=full_ms/st_ms,
           note='full teacher = 119M encoder + head; student pure LPV-SSM no encoder; CPU measurement fills archive head-only gap')
json.dump(res, open(AUD/'e7_bench.json', 'w'), indent=2)
log('E7_BENCH_COMPLETE full speedup', round(full_ms/st_ms, 1), 'head-only', round(th_ms/st_ms, 2))