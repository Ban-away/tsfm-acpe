
import sys
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.stdout.reconfigure(encoding="utf-8")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
cfg = load_config(None, {"data.kind":"ncmapss","data.path":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
print("labels_df列:", list(labels_df.columns))
print("机组数:", labels_df["unit"].nunique())
for u in [2,5,10,16,18,11,14,15,20]:
    try:
        lab = label_row(labels_df, u)
        print(f"u{u}: t_s_row={lab.t_s_row}")
    except Exception as ex:
        print(f"u{u}: 异常 {str(ex)[:60]}")
