"""Usage: python mapna.py path_to_published_xlsx. Audit only the calendar and completeness."""
from pathlib import Path
import hashlib,sys,json,datetime as dt,collections,math
import openpyxl
assert __debug__
path=Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest()=='a0110cbb58fbcc88c06f556c776f36b7ffc5cc04a6654fa63a4604b0f091ef11'
z=openpyxl.load_workbook(path,read_only=True,data_only=True)
assert len(z.worksheets)==1
s=z.worksheets[0]
it=s.iter_rows(values_only=True)
header=next(it)
dates=[]; extra=collections.Counter(); disagree=missing=0
for row in it:
    date,time,stamp,x,*other=row
    for j,y in enumerate(other):
        if y is not None:extra[j+5]+=1
    if not isinstance(x,(int,float)) or not math.isfinite(x):missing+=1
    if dt.datetime.combine(date.date(),time)!=stamp:disagree+=1
    dates.append(stamp)
gaps=collections.Counter(round((b-a).total_seconds()) for a,b in zip(dates,dates[1:]))
qc={'records':len(dates),'nonempty_extra_columns':dict(extra),'missing_temperature':missing,
    'timestamp_mismatch':disagree,'start':min(dates).isoformat(),'end':max(dates).isoformat(),
    'total_span_hours':(max(dates)-min(dates)).total_seconds()/3600,'unique':len(set(dates)),
    'step_s':dict(sorted(gaps.items())),'header':[x for x in header if x is not None]}
print(qc)
(Path(__file__).with_name('mapna_summary.json')).write_bytes((json.dumps(qc,indent=2)+'\n').encode())
