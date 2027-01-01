"""Cross-check solver on precommitted eligibility graph with exhaustive enumeration."""
import sys,itertools,math
from pathlib import Path
from collections import defaultdict
from match import lock, seal, json

assert __debug__
root=Path(sys.argv[1])
old=Path(sys.argv[2])
edges=[]
def collect(frame,event,arg):
    if frame.f_code is lock.__code__ and event=='return':edges.extend(frame.f_locals['candidates'])
sys.setprofile(collect)
try:
    obj,report=lock(root,old)
finally:
    sys.setprofile(None)
assert report==json.loads((Path(__file__).parent/'locked.json').read_bytes())
rows=defaultdict(list)
for rec in edges:rows[rec['k']].append(rec)
assert len(rows)==len(obj['controls'])
# Since all reachable events were assigned, only full assignments need to be examined.
def allowed(raw):
    for a,b in itertools.combinations(raw,2):
        if abs(a['day']-b['day'])<30 and set(a['key']) & set(b['key']):return False
    return True
plans=[p for p in itertools.product(*rows.values()) if allowed(p)]
costs=[math.fsum(s['cost'] for s in p) for p in plans]
assert costs.count(min(costs))==1 and list(plans[costs.index(min(costs))])==obj['controls']
print('feasible assignments at full cardinality:',len(plans),'unique minimum: yes')
