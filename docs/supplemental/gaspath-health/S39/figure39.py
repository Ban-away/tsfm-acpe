"""Generate the thesis vector figure from the two frozen aggregate files."""
from pathlib import Path
import csv,sys
D=Path(__file__).parent
def get(k):
 with (D/(k+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def render():
 out=[r"""\begin{tikzpicture}[x=1cm,y=1cm,font=\fontsize{9.5pt}{11.5pt}\selectfont]
\definecolor{shaftline}{RGB}{26,72,109}
\definecolor{heatline}{RGB}{149,69,34}
\tikzset{nav/.style={shaftline,line width=1pt,line join=round},heat/.style={heatline,line width=1pt,dash pattern=on 3pt off 1.5pt,line join=round}}"""]
 timing=get('timing');cross=get('cross')
 for panel in (0,1):
  left=0. if not panel else 6.80
  w=5.10
  out.append(r'\begin{scope}[shift={('+str(left)+',0)}]')
  if panel==0:
   X=lambda x:(x+12)*w/24
   Y=lambda y:(y+1)*3
   ticks=range(-12,13,4);ys=[-1,-.8,-.6,-.4,-.2,0,.2]
   labels=['1 秒差分','8 秒差分']
   cols=[[(float(v['lag']),float(v['mean'])) for v in timing if v['phase']=='2' and v['subset']=='moving' and v['speed']=='corrected' and v['difference']==d] for d in ['1','8']]
   xlab=r'导叶反馈相对转速的时移/s';ylab='相关系数';title='（a）秒级变化的相关性'
   out.append(r'\draw[black!35,densely dotted] (2.55,0)--(2.55,3.6);')
  else:
   X=lambda x:x*w/40
   Y=lambda y:y*.036
   ticks=range(0,41,10);ys=range(0,101,20)
   labels=['未修正','导叶修正']
   cols=[[(float(v['amplitude']),100*float(v['added'])) for v in cross if v['estimate']==v['limits']==d] for d in ['plain','shaft']]
   xlab=r'折合转速偏移幅值/$(\mathrm{r/min})$';ylab=r'新增确认比例/\%';title='（b）仅对折合转速附加偏移'
  for y in ys:
   out.append(r'\draw[black!17] (0,%.4f)--(5.10,%.4f);'%(Y(y),Y(y)))
   out.append(r'\node[left] at (0,%.4f) {$%s$};'%(Y(y),y))
  out.append(r'\draw[black!80] (0,3.6)--(0,0)--(5.10,0);')
  for x in ticks:out.append(r'\draw (%.4f,0)--++(0,-.07) node[below] {$%s$};'%(X(x),x))
  out.extend([r'\node[rotate=90] at (-.98,1.8) {'+ylab+'};',r'\node at (2.55,-.76) {'+xlab+'};',r'\node at (2.55,-1.31) {'+title+'};'])
  for c,serie in enumerate(cols):
   assert len(serie)==(6 if panel else 25)
   pts=['(%.5f,%.5f)'%(X(x),Y(y)) for x,y in serie]
   tag=['nav','heat'][c];l=.26+2.5*c
   out.append(r'\draw[%s] '%tag+'--'.join(pts)+';')
   out.append(r'\draw[%s] (%.2f,4.01)--(%.2f,4.01) node[right,black] {%s};'%(tag,l,l+.55,labels[c]))
   for pp in (pts if panel else [pts[12]])+['(%.3f,4.01)'%(l+.275)]:
    out.append((r'\fill[shaftline] '+pp+r' circle[radius=1.8pt];') if c==0 else (r'\fill[heatline] '+pp+r' ++(-1.7pt,-1.7pt) rectangle ++(3.4pt,3.4pt);'))
  out.append(r'\end{scope}')
 out.append(r'\end{tikzpicture}')
 return '\n'.join(out)+'\n'
if __name__=='__main__':Path(sys.argv[1]).write_bytes(render().encode('utf8'))
