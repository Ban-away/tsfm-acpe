import sys, json
sys.path.insert(0, '/root/autodl-tmp/gemini_exp_1225/code')
from pathlib import Path
import numpy as np, torch
from src.data.dataset import load_prepared
from src.models.tsfm_backbones import UnifiedTSFMAdapter, probe_backbone_status

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
MODELS = Path('/root/autodl-tmp/models')
bks = ['chronos2','random_chronos2','flowstate','tirex2','moirai2','sundial','timesfm25','granite_ttm','moment']
status = probe_backbone_status(MODELS)
# window counts per fam
counts = {}
for fam in ['DS02','DS04','HPC','HPTLPT']:
    m = np.load(OUT/'prepared'/fam/'meta.npz', allow_pickle=True)
    counts[fam] = len(m['info'])
print('window counts', counts)
x = torch.tensor(np.asarray(load_prepared(OUT/'prepared'/'DS02').U[:2]), device='cuda', dtype=torch.float32)
report = {}
for bk in bks:
    st = status.get(bk, {}).get('status')
    if st != 'READY':
        report[bk] = {'status': st}
        print(bk, 'NOT READY', st)
        continue
    try:
        ad = UnifiedTSFMAdapter(bk, MODELS, device='cuda')
        with torch.no_grad():
            h4, glb = ad.encode(x)
        P, D = int(h4.shape[2]), int(h4.shape[3])
        # PCA cache tokens fp16: N*4*P*32*2 bytes ; global N*32*2
        sizes = {fam: round(n*4*P*32*2/1e9, 3) for fam, n in counts.items()}
        total = round(sum(sizes.values()), 3)
        report[bk] = {'status': 'READY', 'P': P, 'D': D, 'cache_GB_per_fam': sizes, 'total_GB_4fam': total}
        print(bk, 'P=', P, 'D=', D, 'total_GB_4fam=', total, sizes)
        del ad
        torch.cuda.empty_cache()
    except Exception as e:
        report[bk] = {'status': 'ENCODE_ERROR', 'error': f'{type(e).__name__}: {e}'}
        print(bk, 'ENCODE_ERROR', type(e).__name__, str(e)[:200])
        torch.cuda.empty_cache()
json.dump(report, open(OUT/'e5_cache_probe.json','w'), indent=2)
print('PROBE_DONE')
