import importlib, sys, json
sys.path.insert(0, '.')
m = importlib.import_module('scripts.02_run_e0_repro_and_baselines')
print('02 import OK, methods:', len(m.E0_METHODS))
c = importlib.import_module('scripts.e0_c2_masked')
print('c2m import OK')
a = importlib.import_module('scripts.e0_audit_and_leakprep')
print('audit import OK')
g = importlib.import_module('scripts.e0_merge_and_accept')
print('merge import OK')
r = json.load(open('/root/autodl-tmp/gemini_exp_1225/labels/DS02.json'))
print('labels row0:', r[0])
print('n_rows:', len(r))
import numpy as np
b = m.load_prepared if hasattr(m, 'load_prepared') else None
from src.data.dataset import load_prepared
from pathlib import Path
bundle = load_prepared(Path('/root/autodl-tmp/gemini_exp_1225/prepared/DS02'), load_sensors=True)
x, masks = m._build_c2_feature_and_masks(bundle)
print('c2 feats', x.shape, 'masks', masks.shape, 'allowed per target', masks.sum(1).tolist())
print('SMOKE_OK')
