data = open("/root/autodl-tmp/scripts/p0_ncm.py", "rb").read()
def rep(old, new, label, count=1):
    global data
    o = old.encode(); n = new.encode()
    assert data.count(o) == count, f"{label}: {data.count(o)} expect {count}"
    data = data.replace(o, n)
    print("ok:", label)
rep('parser.add_argument("--no-film", action="store_true")\nargs = parser.parse_args()',
    'parser.add_argument("--no-film", action="store_true")\nparser.add_argument("--c-dim", type=int, default=4)\nargs = parser.parse_args()',
    "arg")
rep('N_CH = len(adapter.var_names()[0]); N_W = 4',
    'N_CH = len(adapter.var_names()[0]); N_W = args.c_dim',
    "nw")
rep('ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]',
    'ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"][:,:N_W],ud["cyc"]',
    "slice", count=2)
open("/root/autodl-tmp/scripts/p0_ncm.py", "wb").write(data)
print("c-dim ready")
