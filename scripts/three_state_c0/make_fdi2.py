s = open("/root/autodl-tmp/scripts/p0_fdi.py", encoding="utf-8").read()
old = 'log(f"C-MAPSS dynamic split: tu={len(tu)} units, train_windows~{_cum}, TEST={TEST}")\n'
assert s.count(old)==1, s.count(old)
s = s.replace(old, '')
open("/root/autodl-tmp/scripts/p0_fdi.py","w",encoding="utf-8").write(s)
print("ok removed leftover log; remaining tu refs:", s.count("len(tu)"))
