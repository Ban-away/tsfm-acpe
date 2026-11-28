data = open("/root/autodl-tmp/scripts/p0_ncm.py", "rb").read()
def rep(old, new, label):
    global data
    o = old.encode(); n = new.encode()
    assert data.count(o) == 1, f"{label}: {data.count(o)}"
    data = data.replace(o, n)
    print("ok:", label)
rep('parser.add_argument("--c-dim", type=int, default=4)',
    'parser.add_argument("--c-dim", type=int, default=4)\nparser.add_argument("--no-vae", action="store_true")\nparser.add_argument("--concat", action="store_true")',
    "args")
rep('    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film=True):\n        super().__init__()\n        enc_dim = ns * dm\n        self.to_mu = nn.Linear(enc_dim, lat)\n        self.to_logvar = nn.Linear(enc_dim, lat)',
    '    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film=True, use_vae=True, concat=False):\n        super().__init__()\n        enc_dim = ns * dm\n        self.use_vae = use_vae; self.concat = concat\n        in_dim = enc_dim + (cond_dim if concat else 0)\n        self.to_mu = nn.Linear(in_dim, lat)\n        self.to_logvar = nn.Linear(in_dim, lat)',
    "init")
rep('        flat = pooled.reshape(B, -1)\n        mu = self.to_mu(flat); lv = self.to_logvar(flat)\n        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)',
    '        flat = pooled.reshape(B, -1)\n        if self.concat:\n            flat = torch.cat([flat, cond], dim=-1)\n        mu = self.to_mu(flat); lv = self.to_logvar(flat)\n        if self.use_vae:\n            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)\n        else:\n            z = mu; lv = torch.zeros_like(lv)',
    "forward")
rep('head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP, use_film=(not args.no_film)).cuda()',
    'head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP, use_film=(not args.no_film), use_vae=(not args.no_vae), concat=args.concat).cuda()',
    "head")
rep('"dataset":args.dataset,"use_film":(not args.no_film)},',
    '"dataset":args.dataset,"use_film":(not args.no_film),"no_vae":args.no_vae,"concat":args.concat},',
    "config")
open("/root/autodl-tmp/scripts/p0_ncm.py", "wb").write(data)
print("supp options ready")
