"""Reproduce the two-panel figure using only stage aggregates."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
p=Path(__file__).resolve().parent
have={f.name for f in font_manager.fontManager.ttflist}
font=next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei'] if f in have)
ink='#142f45';grey='#526b7e';teal='#087d74';red='#b84420';blue='#2e608c'
mpl.rcParams.update({'font.family':font,'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
 'axes.edgecolor':'#ccd7df','axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,
 'text.color':ink,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.axisbelow':True})
a=pd.read_csv(p/'profile.csv');b=pd.read_csv(p/'risk.csv')
fig,(left,right)=plt.subplots(1,2,figsize=(11.8,4.7),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(left=.07,right=.97,bottom=.18,top=.76,wspace=.31)
def curve(method,field,label,color,style,lw):
 d=a.loc[a.method==method]
 left.plot(d.hour,2*d[field],ls=style,lw=lw,label=label,color=color)
for n in (72,144):left.axvline(n,ls=':',lw=.9,c='#839bad')
left.grid(axis='y',color='#e5ecf1')
curve('odd','monitored','差分模型的长期残差',teal,'-',2.45)
curve('rolling','monitored','24 小时滚动参照',red,'-',1.6)
curve('odd','tracked','同一差分模型的跟踪残差',blue,'--',1.8)
left.set(xlim=(0,168),ylim=(-2.22,2.4),xticks=range(0,169,24),yticks=[-2,-1,0,1,2],xlabel='自偏移开始的时间 / h',ylabel='相对原记录的残差变化 / ℃')
left.legend(loc='lower left',frameon=False,fontsize=9.4)
for x,t in [(36,'逐渐形成'),(108,'平台保持'),(156,'撤除')]:left.text(x,2.2,t,ha='center',va='center',fontsize=9,color=grey)
def metric(m):
 u=b[(b.method==m)&(b.phase=='ramp')].set_index('endpoints')
 return 100*pd.Series([u.loc[1,'new_run'],u.loc[1,'quiet_new'],u.loc[6,'quiet_new']])
for method,c,label,shift in [('old_strict',ink,'原严格约束',.16),('odd',teal,'差分模型',-.16)]:
 val=metric(method);ys=[y+shift for y in (2,1,0)]
 right.barh(ys,val,height=.275,color=c,label=label)
 for y,v in zip(ys,val):right.text(v+1.3,y,str(Decimal(str(v)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)),va='center',fontsize=9.5,c=c)
right.grid(axis='x',color='#e5ecf1')
right.set(xlim=(0,106),ylim=(-.51,2.85),yticks=[2,1,0],yticklabels=['新增至少 1 次','原记录安静\n新增至少 1 次','原记录安静\n连续新增 6 点'],xlabel='形成期内满足条件的比例 / %')
right.legend(loc='upper left',ncol=2,frameon=False,fontsize=9.5)
for ax,t in zip((left,right),['（a）同一段 2 ℃ 偏移在不同输出中的保留程度','（b）改变确认要求后的比较']):
 ax.set_title(t,loc='left',pad=11,fontsize=11.4,weight='bold')
 ax.tick_params(length=0,pad=5)
fig.text(.053,.932,'持续偏移的保留与确认',fontsize=16,weight='bold')
fig.text(.053,.034,'左图为正向扰动。右图按正负两个方向取平均，再按运行段等权汇总。原记录安静指同一形成期 72 小时内未出现确认。共 16 段、30 个起点。',color=grey,fontsize=9)
fig.savefig(p/'results.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(p/'results.png',dpi=180)
