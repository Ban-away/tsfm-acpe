s = open("/root/autodl-tmp/scripts/p0_fdi.py", encoding="utf-8").read()
old = 'wt = np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])'
new = 'wt = np.array(window_ends(X.shape[0],W,1,STR))'
n = s.count(old)
assert n>=1, n
s = s.replace(old, new)
open("/root/autodl-tmp/scripts/p0_fdi.py","w",encoding="utf-8").write(s)
print("ok removed t>=W filter, count", n)
