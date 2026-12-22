import numpy as np,pandas as pd,os
from pathlib import Path
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
os.chdir(P)
F=next(P.parents[3].glob('2-*/Yet-*/figures'))
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10.2,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','axes.axisbelow':True})
blue='#185383';red='#b44e25';green='#207462'
nc='DS01 DS02 DS03 DS04 DS05 DS06 DS07 DS08a DS08c'.split()
ag='HPT HPC HPTLPT LPCHPC ALL'.split()
def save(f,name):
 f.savefig(F/('evidence-'+name+'.pdf'),bbox_inches='tight',pad_inches=.05);plt.close(f)
def bars(ax,labels,values,ylab,legend=True,rotate=0):
 t=np.arange(len(labels))
 for j,(key,y) in enumerate(values.items()):
  ax.bar(t+(j-(len(values)-1)/2)*.24,y,width=.22,color=[blue,red,green][j],label=key)
 ax.set_xticks(t,labels,rotation=rotate);ax.grid(axis='y',color='.87',lw=.6);ax.set_ylabel(ylab)
 if legend:ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False,ncol=len(values),handlelength=1.3)

q=dict(np.load('tra_dist.npz'))
fig,ax=plt.subplots(1,2,figsize=(6.1,2.95),layout='constrained')
for b,arr,title in zip(ax,[q['tr'],q['te'][q['y']==0]],['（a）健康训练窗口','（b）健康测试窗口']):
 b.scatter(arr[:,1],arr[:,2],s=4,alpha=.27,lw=0,c=blue,rasterized=True)
 b.axhline(np.percentile(q['tr'][:,2],75),lw=1,ls='--',color=red)
 b.set_xlabel('油门杆角度均值 / (°)');b.set_ylabel('油门杆角度极差 / (°)')
 b.set_title(title,fontsize=10);b.grid(axis='y',color='.86',lw=.5)
 b.set_xlim(20,90);b.set_ylim(-1,max(q['tr'][:,2].max(),q['te'][q['y']==0,2].max())+2)
save(fig,'tra')
b=pd.read_csv('audit_tra.csv')
b=b[(b.unit>0)&(b.stage=='H')&(b.seed!=123)]
fig,axes=plt.subplots(1,2,figsize=(6.1,3.0),layout='constrained')
for j,ax in enumerate(axes):
 w=b[b.g==j].groupby(['unit','model']).rate.mean().unstack()*100
 bars(ax,['u'+str(i) for i in w.index],{'完整模型':w.full,'无调制模型':w['no']},'误报率 / %')
 ax.set_xlabel(['（a）较小极差组','（b）较大极差组'][j]);ax.set_ylim(0,[3,42][j])
save(fig,'tra-error')
print(q['tr'][:,2].max(),q['te'][q['y']==0,2].max())

