import h5py, numpy as np, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
with h5py.File("/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "r") as f:
    for sp in ("dev", "test"):
        units = sorted(set(np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()))
        print(f"{sp} split: {len(units)} units = {units}")
        for u in units[:3]:
            m = f["A_"+sp][:, 0] == u
            print(f"  u{u}: {m.sum()} rows, cyc {f['A_'+sp][m,1].min()}-{f['A_'+sp][m,1].max()}")
