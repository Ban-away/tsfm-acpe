"""Generate an ordinal phase comparison from aggregate differences only."""
from pathlib import Path
import csv,sys
def render():
 with Path(__file__).with_name('phases.csv').open(encoding='utf-8') as f:
  data={(r['left'],r['right']):r for r in csv.DictReader(f)}
 out=[r"""\begin{tikzpicture}[x=1cm,y=1cm,font=\fontsize{9.5pt}{11pt}\selectfont]
\definecolor{shafttone}{RGB}{26,72,109}
\definecolor{hot}{RGB}{149,69,34}"""]
 panels=[('corr_T',[0,10,20],-6,29,r'（a）修正均温差/$^{\circ}\mathrm{C}$'),
         ('corr_P',[0,10,20,30],-9,38,'（b）修正压力差/kPa'),
         ('corr_N',[0,20,40,60,80],-14,103,r'（c）折合转速修正值之差/$(\mathrm{r/min})$'),
         ('fuel',[-300,-200,-100,0,100],-360,202,r'（d）供气流量差/$(\mathrm{Nm^3/h})$')]
 for n,(key,sc,lo,hi,lab) in enumerate(panels):
  y=lambda x:2.53*(x-lo)/(hi-lo)
  q=lambda a,b:float(data[a,b][key])
  d=[q('early','rise'),q('early','rise')+q('rise','plateau'),q('early','after'),q('early','late')]
  assert abs(d[1]+q('plateau','after')-d[2])<1.e-4
  out.append(r'\begin{scope}[shift={(%.2f,%.2f)}]'%(6.6*(n%2),-4.03*(n//2)))
  for v in sc:
   color='black!65' if not v else 'black!16'
   out.append(r'\draw[%s] (0,%.4f) node[left,black] {$%s$}--(5.45,%.4f);'%(color,y(v),v,y(v)))
  out.append(r'\draw[black!65] (0,2.53)--(0,0)--(5.45,0);')
  for j,v in enumerate(d):
   x=.70+1.35*j;c='shafttone' if n in (1,2) else 'hot'
   label=['升高后','回落前','回落后','后期'][j]
   out.append(r'\fill[%s!83] (%.4f,%.4f) rectangle (%.4f,%.4f);'%(c,x-.31,y(0),x+.31,y(v)))
   out.append(r'\node[%s,inner sep=1.7pt] at (%.4f,%.4f) {$%+.1f$};'%('above' if v>=0 else 'below',x,y(v),v))
   out.append(r'\node[below] at (%.4f,0) {%s};'%(x,label))
  out.append(r'\node at (2.73,-.78) {'+lab+'};')
  out.append(r'\end{scope}')
 out.append(r'\end{tikzpicture}')
 return '\n'.join(out)+'\n'
if __name__=='__main__':Path(sys.argv[1]).write_bytes(render().encode('utf8'))
