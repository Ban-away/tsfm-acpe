import os, subprocess, glob
# find scripts that reference dyn_1360226 or build it
roots = ['/root/autodl-tmp/scripts', '/root/autodl-tmp/code/scripts', '/root/autodl-tmp']
hits = []
for r in ['/root/autodl-tmp/scripts', '/root/autodl-tmp/code/scripts', '/root/autodl-tmp/joint_1224', '/root/autodl-tmp/verify_4330039', '/root/autodl-tmp/stage5_1224']:
    if not os.path.isdir(r): continue
    for dp, dn, fn in os.walk(r):
        dn[:] = [d for d in dn if d not in ('__pycache__', '.git', 'node_modules')]
        for f in fn:
            if f.endswith(('.py', '.sh', '.md')):
                p = os.path.join(dp, f)
                try:
                    t = open(p, encoding='utf-8', errors='replace').read()
                except Exception:
                    continue
                if 'dyn_1360226' in t and ('savez' in t or 'def build' in t or 'X=' in t or "['X']" in t or 'window' in t.lower()):
                    hits.append(p)
print('candidate builders:')
for h in sorted(set(hits)): print(' ', h)
# also list top-level scripts dir
print('--- /root/autodl-tmp/scripts listing (py only, name filter)')
for f in sorted(glob.glob('/root/autodl-tmp/scripts/*.py')):
    print(' ', os.path.basename(f))
