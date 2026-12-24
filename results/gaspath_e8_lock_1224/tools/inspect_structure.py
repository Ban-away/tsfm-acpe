# t4 integrator: inspect CSV structures for archive artifact generation (read-only).
import pandas as pd, json
from pathlib import Path
ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")

def show(name, df, n=3):
    print(f"== {name}: {df.shape[0]} rows x {df.shape[1]} cols")
    print("cols:", list(df.columns))
    print(df.head(n).to_string(index=False)[:1500])
    print()

e8u = pd.read_csv(ROOT/'e8_1224'/'e8_unit.csv')
show('e8_unit', e8u)
print('e8_unit seeds:', sorted(e8u.seed.unique()), 'models:', sorted(e8u.model.unique()))
print(e8u.groupby(['family','model','seed']).size().unstack(fill_value=0).to_string())
print('units per family:', e8u.groupby('family').unit.unique().to_dict())
print()

for f in ['final.csv','AG.csv','AGunit.csv','combination.csv']:
    p = ROOT/'joint_1224'/f
    if p.exists():
        show('joint/'+f, pd.read_csv(p))
    else:
        print('MISSING joint/'+f)

p = ROOT/'stage5_1224'/'methods.csv'
print('stage5 methods.csv exists:', p.exists())
if p.exists():
    s5 = pd.read_csv(p)
    print('stage5 models:', sorted(s5.model.unique()) if 'model' in s5.columns else s5.columns.tolist())
    show('stage5/methods', s5)

for f in ['summary.csv','noise_summary.csv','status.json']:
    p = ROOT/'age_1224'/f
    print('age/'+f, 'exists:', p.exists())

print()
print('== joint_1224 top-level files ==')
print(sorted(x.name for x in (ROOT/'joint_1224').iterdir() if x.is_file()))