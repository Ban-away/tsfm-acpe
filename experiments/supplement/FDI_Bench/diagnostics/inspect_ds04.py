import pandas as pd
p = "/root/autodl-tmp/data/FDI-Bench/DS04/parquet/test.parquet"
d = pd.read_parquet(p)
print(d.columns.tolist())
print(d[[c for c in d.columns if "fault" in c]].head().to_string())
