import os, glob
# find writer of raw {fam}.npz with X,Y,info (the window builder)
print('=== writers of raw npz (X+Y+info savez) ===')
for dp, dn, fn in os.walk('/root/autodl-tmp'):
    dn[:] = [d for d in dn if d not in ('__pycache__', '.git', 'data', 'models', 'archives', 'chronos-src', 'node_modules', 'ck_e5', 'e5_out')]
    if dp.count('/') > 7: dn[:] = []
    for f in fn:
        if f.endswith('.py'):
            p = os.path.join(dp, f)
            try: t = open(p, encoding='utf-8', errors='replace').read()
            except Exception: continue
            if 'savez' in t and "'info'" in t and ("'X'" in t or '"X"' in t) and ("'Y'" in t or '"Y"' in t):
                print(' ', p)
print('=== scripts with 128 window + 60 stride + flight/cyc ===')
for dp, dn, fn in os.walk('/root/autodl-tmp'):
    dn[:] = [d for d in dn if d not in ('__pycache__', '.git', 'data', 'models', 'archives', 'chronos-src', 'node_modules', 'ck_e5', 'e5_out')]
    if dp.count('/') > 7: dn[:] = []
    for f in fn:
        if f.endswith('.py'):
            p = os.path.join(dp, f)
            try: t = open(p, encoding='utf-8', errors='replace').read()
            except Exception: continue
            if ('128' in t and '60' in t and ('h5py' in t or 'adapter' in t or 'load_unit' in t)
                and ('cyc' in t or 'flight' in t) and 'savez' in t):
                print(' ', p)
print('=== dyn dir all files ===')
for f in sorted(glob.glob('/root/autodl-tmp/dyn_1360226/*')):
    if not f.endswith(('.npy','.npz','.pt','.json')): print(' ', os.path.basename(f))
