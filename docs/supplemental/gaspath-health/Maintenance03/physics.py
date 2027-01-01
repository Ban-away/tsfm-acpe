"""Qualification only. Read metadata and controls; do not execute the archived generator."""
import ast,collections,hashlib,json,sys,zipfile
from pathlib import Path

import h5py
import numpy as np
import openpyxl

assert __debug__
here=Path(__file__).resolve().parent
root,source=map(Path,sys.argv[1:3])
output={}
def verified(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    return p
# Published single-mode compressor-fouling workbook, not the real unit workbook.
f=verified(source/'0-CF.xlsx','0113bcf844722422c033a36c7c0ffb8e5d31521a094b60d5ecc79143cf24287c')
workbook=openpyxl.load_workbook(f,data_only=True)
assert len(workbook.worksheets)==1 and workbook.active.max_column==9
header,*rows=list(workbook.active.values)
assert header==('σG,c','ση,c','σG,T','ση,T','ΔP2','ΔT2','ΔT3','ΔT4','P')
grid=collections.Counter(row[:4]+(row[-1],) for row in rows)
settings=sorted(set(x[:4] for x in grid))
loads=sorted(set(x[-1] for x in grid))
assert all(grid[s+(load,)]==10 for load in loads for s in settings)
assert not any(x.comment for row in workbook.active for x in row)
a=np.array(settings)
rank=int(np.linalg.matrix_rank(np.round(1000*(a[1:,:2]-a[:1,:2]))))
assert len(grid)==28 and len(rows)==280 and rank==1
assert np.allclose(1-a[:,0],2*(1-a[:,1]),rtol=0,atol=1e-12)
assert np.allclose(np.diff(a[:,0]),.01) and np.allclose(np.diff(a[:,1]),.005)
output['muse']=dict(rows=len(rows),loads=loads,settings=settings,repeat=10,
    columns=header,rank_after_centering=rank,healthy_rows=sum(r[:4]==(1,1,1,1) for r in rows),
    multiple_T4_values_per_cell=sum(len({r[7] for r in rows if r[:4]+(r[-1],)==g})>1 for g in grid))
# Check for a real event axis rather than an empty schema. No test response read.
def names(h,key):return [x.decode() for x in h[key][:].ravel()]
for lib,folder in [('agtf30','AGTF30'),('ncmapss','N-CMAPSS/data_set')]:
    items={}
    for file in sorted((root/folder).glob('*.h5')):
        with h5py.File(file,'r') as h:
            row={'A':names(h,'A_var'),'T':names(h,'T_var'),'event_rows':len(h['events']) if 'events' in h else None}
            if lib=='agtf30':
                row.update(n_units=len(h['units']),n_cycles=len(h['cycles']),
                           slot_replacements=int(sum(int(v) for v in h['units']['replacements'])))
                assert row['event_rows']==0
            else:
                assert row['event_rows'] is None and row['A']==['unit','cycle','Fc','hs']
            items[file.name]=row
    output[lib]=items
assert len(output['agtf30'])==5 and len(output['ncmapss'])==9
versions={'generator.zip':'54ef7980fee9a4fdf50dfc9b359525d1687aed043744f6ed3358caaa1b8f0198',
          'generator131.zip':'71c0968c4903934f23bbf7c3e76848c9b81c5cf8a41d93c69eafd2c8568cc256'}
signatures=[]
for name,h in versions.items():
    with zipfile.ZipFile(verified(source/name,h)) as z:
        def lookup(path):
            q,=[n for n in z.namelist() if n.endswith('/'+path)]
            return z.read(q)
        engine=lookup('agtf30_gen/gen_engine.py')
        scenario=lookup('agtf30_mixer/scenario.py')
        guide=lookup('agtf30_mixer/README.md')
        fn,=[x for x in ast.parse(engine).body if isinstance(x,ast.FunctionDef) and x.name=='apply_events']
        fail,=[x for x in ast.walk(fn) if isinstance(x,ast.Raise)]
        assert isinstance(fail.exc,ast.Call) and fail.exc.func.id=='NotImplementedError'
        assert b'"maintenance": "none"' in scenario and b'must stay off in v1' in guide
        signatures.append(dict(apply_events_line=fn.lineno,exception_line=fail.lineno,
            hashes=[hashlib.sha256(x).hexdigest() for x in [engine,scenario,guide]]))
assert signatures[0]==signatures[1]
output['source_checks']=signatures[0]
(here/'physics.json').write_bytes((json.dumps(output,ensure_ascii=False,indent=2)+'\n').encode())
print(output['muse'])
print('units and cycles',sum(v['n_units'] for v in output['agtf30'].values()),
      sum(v['n_cycles'] for v in output['agtf30'].values()),'maintenance hook',signatures[0]['exception_line'])
