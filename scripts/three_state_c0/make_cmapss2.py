data = open("/root/autodl-tmp/scripts/p0_cmapss.py", "rb").read()
old = 'tu = list(adapter.units(("calib","hold"))); TEST = list(adapter.units(("test",)))'
new = '''_all_tr = sorted(adapter._train["unit"].unique().tolist())
_all_te = sorted(adapter._test["unit"].unique().tolist())
tu = []; _cum = 0
for u in _all_tr:
    _r = labels_df[labels_df.unit==u]
    if len(_r)==0: continue
    _ts = int(_r.iloc[0].t_s_row)
    if _ts <= 70: continue
    _ud = adapter.load_unit(u); _wt = window_ends(_ud["X"].shape[0],W,1,STR)
    _c = sum(1 for t in _wt if t+1<_ts)
    if _c>0:
        tu.append(u); _cum+=_c
    if _cum>=1700: break
TEST = [u for u in _all_te if u not in tu][:4]
log(f"C-MAPSS dynamic split: tu={len(tu)} units, train_windows~{_cum}, TEST={TEST}")'''
assert data.count(old.encode())==1
data = data.replace(old.encode(), new.encode())
open("/root/autodl-tmp/scripts/p0_cmapss.py","wb").write(data)
print("ok dynamic split")
