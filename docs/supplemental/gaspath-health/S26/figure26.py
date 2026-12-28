"""Render the study summary locally from aggregate CSV files."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib import font_manager
p=Path(__file__).parent
native={f.name for f in font_manager.fontManager.ttflist}
font=next((x for x in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei') if x in native),None)
if not font: raise RuntimeError('A Chinese font is required.')
plt.rcParams.update({'font.family':font,'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
dark='#1A3446';blue='#285984';green='#0F776F';rust='#B25A33';grey='#637889'
fig,axs=plt.subplots(1,3,figsize=(13.8,4.35))
fig.subplots_adjust(left=.085,right=.974,bottom=.22,top=.77,wspace=.61)
def base(ax,title,unit,xmax,ticks):
 ax.set_title(title,loc='left',size=12,color=dark,fontweight='bold',pad=25)
 ax.grid(axis='x',color='#dfe6ec',lw=.8);ax.set_axisbelow(True)
 ax.set_xlim(0,xmax);ax.set_xticks(ticks);ax.tick_params(length=0,pad=6,colors=dark)
 ax.spines['bottom'].set_color('#A9B6BF');ax.set_xlabel(unit,labelpad=9,color=dark)
a=axs[0];base(a,'（a）跨段首日参照','均温平均绝对误差（℃）',5.65,[0,1,2,3,4,5])
gap=pd.read_csv(p/'gap.csv').query("cohort=='all'").set_index('method')
v=gap.loc[['fixed','last5','previous'],'mae'].to_numpy()
a.barh([2,1,0],v,color=[blue,green,grey],height=.43)
a.set_yticks([2,1,0],['固定历史库','最近五段','上一段末日'])
for j,x in enumerate(v):a.text(x+.09,2-j,f'{x:.2f}',va='center',color=dark)
a.axvline(2,color=rust,lw=1,ls='--')
a=axs[1];base(a,'（b）变负荷时的局部温差','96 秒末分块平均绝对误差（℃）',.485,[0,.1,.2,.3,.4])
v=pd.read_csv(p/'dynamic.csv').query("fold==2 and stratum=='moving' and horizon==96").set_index('method').loc[['linear','power','triple','dual'],'local']
a.barh([3,2,1,0],v,color=[grey,blue,green,rust],height=.48)
a.set_yticks([3,2,1,0],['线性回归','原始注意力','功率增权','双功率键'])
for j,x in enumerate(v):a.text(x+.008,3-j,f'{x:.3f}',va='center',color=dark)
a=axs[2];base(a,'（c）相同门限下的慢变确认','2 ℃ 共同偏移平台同向确认占比（%）',59,[0,10,20,30,40,50])
tab=pd.read_csv(p/'samecut.csv')
for j,(m,l,color) in enumerate([('bounded','原受限更新',blue),('transport','跨段修正',green)]):
 v=tab.loc[tab.method==m,'directional'].values*100
 y=np.array([1.,0.])+.16-.32*j
 a.barh(y,v,label=l,color=color,height=.27)
 for x,k in zip(v,y):a.text(x+1,k,f'{x:.1f}',va='center',color=dark)
a.set_yticks([1,0],['1.978 ℃','1.630 ℃']);a.set_ylim(-.45,1.56)
a.legend(loc='upper left',ncol=2,frameon=False,borderaxespad=0,handlelength=1,fontsize=9)
fig.text(.019,.032,'后期共 30 个运行段。图（a）虚线表示 2 ℃ 的试验幅值。图（b）包含 3 213 个变负荷片段。图（c）固定其余判据，在 16 个运行段中进行 30 次人工扰动重放。',color=grey,fontsize=9.4)
fig.savefig(p/'results.png',dpi=155,facecolor='white')
fig.savefig(p/'results.pdf',facecolor='white')
