"""Reconcile anonymous short-stream counts, MAPNA timestamps and MAGNE attrition.
No unit-level files or network needed. Does not re-establish raw provenance.
"""
import json
from pathlib import Path

assert __debug__
base = Path(__file__).resolve().parent
def read(name):
    return json.loads((base/name).read_text(encoding='utf-8-sig'))

s = read('short_counts.json')
c, q = s['clocks'], s['grid']
n = q['raw_clock']['n']
assert n == c['db']['unique'] == c['tick']['unique'] == 190904
assert c['device']['back'] == 0 and c['device']['unique'] + c['device']['same'] == n
assert c['db']['span'] > c['device']['span']
assert q['sec']['all_means_close'] == q['grid_second_on_integer'] == q['valid_load_seconds'] == 3909
assert q['min']['all_means_close'] == 0
assert c['min_vs_sec']['agree'] == q['min']['n'] == 65
assert q['minute_count_cols'] == 0 and q['unknown_metadata']
assert all(w['valid']==800 and w['bad_minutes'] == w['failed']['entry_nonflat']>0
           for w in q['windows'])
assert sorted(w['offset'] for w in q['windows']) == [0,0,900,900]
print('Time spans (s)', c['db']['span']/1000, c['device']['span']/1000,
      'usable windows', sum(w['bad_minutes']==0 for w in q['windows']))

m = read('mapna_summary.json')
step = {int(k):v for k,v in m['step_s'].items()}
assert m['timestamp_mismatch']==0 and all(k%60==0 and k>=0 for k in step)
assert m['records']==sum(step.values())+1==m['unique']+step[0]
positions = round(m['total_span_hours']*60)+1
miss = sum((s//60-1)*v for s,v in step.items() if s>60)
gaps = sum(v for s,v in step.items() if s>60)
assert positions-m['unique']==miss==930 and gaps==44
assert m['total_span_hours'] < 6000-2000
print('Grid, distinct minutes, extra rows, missing, gaps', positions,m['unique'],step[0],miss,gaps)

w = read('wash_summary.json')
assert w['n_wash_both_rows']+w['single']==w['n_wash']==412
assert sum(w['disposition'].values())==w['single']==28
assert w['disposition']['accepted']==w['n_components']==w['n_neg']==3
assert w['n_pairs']==13 and w['n_components']<10
print('Wash events, pairs, group median, delete-one range',w['n_components'],
      w['n_pairs'],w['median'],w['delete_one_range'])
