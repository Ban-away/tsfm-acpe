s = open("/root/autodl-tmp/scripts/p0_fdi.py", encoding="utf-8").read()
old = '''    train_windows_all=[]; val_windows=[]
    for eid,X,Wm,ts in _train_eng:
        wt = window_ends(X.shape[0],W,1,STR)
        uw = [(X[t-W+1:t+1], Wm[t-W+1:t+1].mean(0)) for t in wt if t+1<ts]
        if not uw: continue
        n_val = max(1,int(len(uw)*val_ratio))
        val_windows.extend(uw[:n_val]); train_windows_all.extend(uw[n_val:])'''
new = '''    _all_wins=[]
    for eid,X,Wm,ts in _train_eng:
        wt = window_ends(X.shape[0],W,1,STR)
        _all_wins.extend([(X[t-W+1:t+1], Wm[t-W+1:t+1].mean(0)) for t in wt if t+1<ts])
    n_val = max(1,int(len(_all_wins)*val_ratio))
    val_windows = _all_wins[:n_val]; train_windows_all = _all_wins[n_val:]'''
assert s.count(old)==1, s.count(old)
s = s.replace(old, new)
open("/root/autodl-tmp/scripts/p0_fdi.py","w",encoding="utf-8").write(s)
print("ok global val split")
