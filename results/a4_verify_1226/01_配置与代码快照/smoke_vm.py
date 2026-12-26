import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
import torch
import a4_verify as base
import a4_verify_vm as vm
from src.models.attention_physics import PhysicsCrossAttentionHead
from src.utils.reproducibility import set_seed

set_seed(42)
B = 4
D = torch.randn(B, 8, 64); C = torch.randn(B, 56); H = torch.randn(B, 4, 9, 32)
a4 = PhysicsCrossAttentionHead(in_tsfm_dim=32, d_model=128, n_heads=4, cdyn_dim=56, **base.A4_BASE)
v = vm.VHead(in_tsfm_dim=32, d_model=128, n_heads=4, cdyn_dim=56, **base.A4_BASE)
m = vm.MHead(in_tsfm_dim=32, d_model=128, n_heads=4, cdyn_dim=56)
cnt = lambda mm: sum(p.numel() for p in mm.parameters())
print("A4 total", cnt(a4), "participating", cnt(a4) - a4.q_shared.numel())
print("V  total", cnt(v), "participating", cnt(v) - v.q_shared.numel())
print("M  total", cnt(m), "participating", cnt(m))
for name, mm in [("A4", a4), ("V", v), ("M", m)]:
    mm.eval()
    with torch.no_grad():
        out, aux = mm(D, C, H)
    print(name, "out", tuple(out.shape), "finite", bool(torch.isfinite(out).all()))
v.load_state_dict(a4.state_dict())
with torch.no_grad():
    oa, _ = a4(D, C, H); ov, _ = v(D, C, H)
print("V!=A4(abs vs tanh):", bool((oa - ov).abs().max() > 1e-6), "maxdiff", float((oa - ov).abs().max()))
part = cnt(m)
print("M within 141025+-5%:", abs(part - 141025) <= 0.05 * 141025, part)
print("V participating==141025:", cnt(v) - v.q_shared.numel() == 141025)
print("SMOKE_VM_OK")
