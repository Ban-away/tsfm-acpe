s = open("/root/autodl-tmp/scripts/p0_skab.py", encoding="utf-8").read()
old = 'ud0 = adapter.load_unit(2)\nctx0 = torch.tensor(((ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()'
new = 'ud0_X = _af[SENSORS].to_numpy(np.float32)[:W]\nctx0 = torch.tensor(((ud0_X-mx)/sx).T, dtype=torch.float32).cuda()'
assert s.count(old)==1, s.count(old)
s = s.replace(old, new)
open("/root/autodl-tmp/scripts/p0_skab.py","w",encoding="utf-8").write(s)
print("ok ud0 fix; remaining adapter refs:", s.count("adapter."))
