import os, glob, re
# 1) any text file mentioning 1360226 (to find creation command/log)
print('=== files mentioning 1360226 (non-data) ===')
cnt = 0
for dp, dn, fn in os.walk('/root/autodl-tmp'):
    dn[:] = [d for d in dn if d not in ('__pycache__', '.git', 'data', 'models', 'archives', 'chronos-src', 'node_modules')]
    if dp.count('/') > 7: dn[:] = []
    for f in fn:
        if f.endswith(('.py', '.sh', '.md', '.log', '.json', '.txt')):
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) > 3_000_000: continue
                t = open(p, encoding='utf-8', errors='replace').read()
            except Exception: continue
            if '1360226' in t and ('savez' in t or 'mkdir' in t or 'python' in t or 'def ' in t):
                print(' ', p); cnt += 1
                if cnt > 40: break
    if cnt > 40: break
# 2) scripts writing .meta.npz with beta/ym/sy
print('=== writers of meta.npz (beta+ym+sy) ===')
for dp, dn, fn in os.walk('/root/autodl-tmp'):
    dn[:] = [d for d in dn if d not in ('__pycache__', '.git', 'data', 'models', 'archives', 'chronos-src', 'node_modules')]
    if dp.count('/') > 7: dn[:] = []
    for f in fn:
        if f.endswith('.py'):
            p = os.path.join(dp, f)
            try: t = open(p, encoding='utf-8', errors='replace').read()
            except Exception: continue
            if 'meta.npz' in t and 'beta' in t and ('ym' in t or 'sy' in t) and 'savez' in t:
                print(' ', p)
print('=== tsfm_acpe data dir ===')
for f in sorted(glob.glob('/root/autodl-tmp/code/src/tsfm_acpe/data/*.py')): print(' ', os.path.basename(f))
