"""Draw only from aggregate tables, with fixed calibration thresholds."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
p=Path(__file__).parent
families={f.name for f in fm.fontManager.ttflist}
cn=next((x for x in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','SimSun') if x in families),'sans-serif')
plt.rcParams.update({'font.family':cn,'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.labelcolor':'#233849','text.color':'#233849','xtick.color':'#496074','ytick.color':'#233849'})
x=pd.read_csv(p/'burden.csv').query("budget<0")
fig,axes=plt.subplots(1,2,figsize=(10.8,4.0))
fig.subplots_adjust(left=.18,right=.977,top=.76,bottom=.18,wspace=.24)
keys=['inside','uniform','constant','outside','blind','peer']
labs=['前馈前 · 学习权重','前馈前 · 等权汇总','等权 · 固定隐藏状态','前馈后 · 学习权重','无同期测量','七支离散度']
c=['#17638e','#b55829'];y=np.arange(len(keys))[::-1]
for n,ax in enumerate(axes):
 for k,co in enumerate(['late_move','grid']):
  d=x.query('cohort==@co').set_index('method').loc[keys]*1
  t=d['background' if n else 'exact'].to_numpy()*100;h=y+.16-k*.32
  if n==0:
   ax.hlines(h,100*d.low,100*d.high,color=c[k],lw=1.6,alpha=.72)
  ax.scatter(t,h,color=c[k],s=26,marker=['o','D'][k],edgecolor='white',linewidth=.45,zorder=3,label=['半小时选片中的变负荷窗口  (2,977)','另取的不重叠变负荷窗口  (10,239)'][k])
  for xx,yy,hi in zip(t,h,100*d.high):
   ax.text(xx+.35 if n else hi+1.1,yy,f'{xx:.1f}',fontsize=8.5,ha='left',va='center',color=c[k])
 ax.set_ylim(-.5,len(y)-.38)
 ax.set_yticks(y,labs if not n else ['']*len(y))
 for a in np.arange(.5,5):ax.axhline(a,color='#e3e8ec',lw=.6,zorder=0)
 ax.set_xlim((0,13) if n else (20,100))
 ax.set_xticks(np.arange(0,13,2) if n else np.arange(20,101,20))
 ax.spines[['left','top','right']].set_visible(False)
 ax.spines['bottom'].set_color('#99aab5')
 ax.tick_params(axis='y',length=0,pad=8);ax.tick_params(axis='x',length=3)
 ax.set_title(['(a)  单支 2 ℃ 斜坡的准确定位比例 / %','(b)  原记录的局部报警比例 / %'][n],pad=11,loc='left',fontsize=11.2)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.552,.997),frameon=False,ncol=2,handletextpad=.3,columnspacing=2.2)
fig.text(.18,.032,'各运行段等权。左图线段为按运行段重抽样的 95% 区间。两组均沿用校准期门限。',fontsize=9,color='#496074')
for suffix in ['png','pdf']:fig.savefig(p/('results.'+suffix),dpi=168,facecolor='white',bbox_inches='tight',pad_inches=.12)
