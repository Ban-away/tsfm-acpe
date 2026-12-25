"""E0/E2 共享 PCA 缓存预热：{fam} {backbone} tokens/global（E0 full-zero / E1 / E2 复用）。"""
import sys
from pathlib import Path
import numpy as np

CODE = Path('/root/autodl-tmp/gemini_exp_1225/code')
sys.path.insert(0, str(CODE))
from src.data.dataset import load_prepared
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
fam = sys.argv[1] if len(sys.argv) > 1 else 'HPC'
bk = sys.argv[2] if len(sys.argv) > 2 else 'chronos2'
pca_dim = int(sys.argv[3]) if len(sys.argv) > 3 else 32
b = load_prepared(OUT / 'prepared' / fam)
ad = UnifiedTSFMAdapter(bk, Path('/root/autodl-tmp/models'), device='cuda')
tok, glb = fit_pca_and_cache(ad, np.asarray(b.U), b.tr_idx, OUT / 'cache' / fam / bk, pca_dim=pca_dim, device='cuda')
assert np.isfinite(np.asarray(tok)).all(), 'tokens non-finite'
assert np.isfinite(np.asarray(glb)).all(), 'global non-finite'
print(f'PCA_{fam}_{bk}_READY pca{pca_dim}', tok.shape, glb.shape, flush=True)
