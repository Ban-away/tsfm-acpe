data = open("/root/autodl-tmp/scripts/p0_unified.py", "rb").read()

def rep(old, new, label):
    global data
    o = old.encode(); n = new.encode()
    assert data.count(o) == 1, f"{label}: {data.count(o)}"
    data = data.replace(o, n)
    print("ok:", label)

rep('args = parser.parse_args()',
    'parser.add_argument("--dataset", type=str, default="DS02")\nparser.add_argument("--no-film", action="store_true")\nargs = parser.parse_args()',
    "args")
rep('DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"\ncfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})',
    'DS_PATHS = {"DS02":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5","DS04":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS04.h5","DS07":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS07.h5"}\nDS_PATH = DS_PATHS[args.dataset]\ncfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS_PATH,"data.dataset":args.dataset})',
    "datapath")
rep('tu = [2,5,10,16,18]; TEST = [11,14,15,20]',
    'if args.dataset == "DS02":\n    tu = [2,5,10,16,18]; TEST = [11,14,15,20]\nelse:\n    tu = [1,2,3,4,5,6]; TEST = [7,8,9,10]',
    "split")
rep('    def __init__(self, ns, dm, win, lat, cond_dim, drop):',
    '    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film=True):',
    "head_init")
rep('        self.film = nn.Linear(cond_dim, lat * 2)',
    '        self.film = nn.Linear(cond_dim, lat * 2)\n        self.use_film = use_film',
    "use_film_attr")
rep('        g, b = self.film(cond).chunk(2, dim=-1)\n        z = z * (1 + g) + b',
    '        if self.use_film:\n            g, b = self.film(cond).chunk(2, dim=-1)\n            z = z * (1 + g) + b',
    "film_bypass")
rep('head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP).cuda()',
    'head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP, use_film=(not args.no_film)).cuda()',
    "head_construct")
rep('"train_windows":len(train_tensors),"head_clip":bool(args.head_clip)},',
    '"train_windows":len(train_tensors),"head_clip":bool(args.head_clip),"dataset":args.dataset,"use_film":(not args.no_film)},',
    "config_save")
open("/root/autodl-tmp/scripts/p0_ncm.py", "wb").write(data)
print("written p0_ncm.py; use_film:", data.count(b"use_film"), "dataset:", data.count(b"args.dataset"))
