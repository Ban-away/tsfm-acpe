import os, glob
hits = []
for r in ['/root/autodl-tmp']:
    for dp, dn, fn in os.walk(r):
        dn[:] = [d for d in dn if d not in ('__pycache__', '.git', 'node_modules', 'data', 'models', 'archives', 'chronos-src', 'ck_e5', 'e5_out')]
        # avoid descending into huge trees
        if dp.count('/') > 6: dn[:] = []
        for f in fn:
            if f.endswith('.py'):
                p = os.path.join(dp, f)
                try:
                    t = open(p, encoding='utf-8', errors='replace').read()
                except Exception:
                    continue
                if 'dyn_1360226' in t and ('savez' in t or 'memmap' in t):
                    hits.append(p)
print('writers referencing dyn_1360226:')
for h in sorted(set(hits)): print(' ', h)
print('--- verify_4330039 dir')
for f in sorted(glob.glob('/root/autodl-tmp/verify_4330039/*.py')): print(' ', os.path.basename(f))
print('--- top-level py mentioning 1360226')
for f in sorted(glob.glob('/root/autodl-tmp/*.py')):
    t = open(f, encoding='utf-8', errors='replace').read()
    if '1360226' in t: print(' ', os.path.basename(f))
