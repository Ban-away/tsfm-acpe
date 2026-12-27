from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mc
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdc9d1','text.color':'#122d43','axes.labelcolor':'#122d43','xtick.color':'#345267','ytick.color':'#345267','pdf.fonttype':42})
a=pd.read_csv(P/'adjusted.csv');t=pd.read_csv(P/'mae.csv'); p=pd.read_csv(P/'diagnostic.csv')
fig=plt.figure(figsize=(12,7.2))
gs=fig.add_gridspec(2,2,left=.118,right=.968,top=.887,bottom=.12,wspace=.47,hspace=.6,height_ratios=[1,1.08],width_ratios=[1,1.14])
ax=fig.add_subplot(gs[0,0]);bx=fig.add_subplot(gs[0,1]);cx=fig.add_subplot(gs[1,:])
blue='#19658a';orange='#bb5427'
def title(ax,s):
 ax.set_title(s,loc='left',size=12,fontweight='bold',pad=13)
def grid(ax):
 ax.set_axisbelow(True);ax.grid(axis='x',color='#dfe6ea',linewidth=.65);ax.tick_params(length=0,pad=6)
grid(ax)
for h,u,c,label in [('up',.13,orange,'上行历史'),('down',-.13,blue,'下行历史')]:
 z=a[(a.field=='temp')&(a.history==h)].set_index('control').loc[['raw','boundary','tracking','last5','control']]
 ax.errorbar(z.effect,np.arange(4,-1,-1)+u,xerr=[z.effect-z.low,z.high-z.effect],fmt='o',ms=5,capsize=2,color=c,label=label,lw=1.5)
ax.set_yticks(range(5),['再加控制响应','再加近五分钟','再加功率跟随差','修正当前边界','原始配对'])
ax.axvline(0,color='#688398',lw=.9)
ax.set_xlim(-.52,.52);ax.set_ylim(-.5,4.6);ax.set_xlabel('排温差及运行段重抽样 95% 区间 / ℃',labelpad=7)
title(ax,'A    同负荷下排温差随校正条件的变化')
ax.legend(loc='lower left',ncol=2,frameon=False,bbox_to_anchor=(0,1.17),fontsize=9)
grid(bx)
v=t[(t['mode']==0)&(t.fold==0)&(t.cohort=='all')].pivot(index='model',columns='target',values='temp').loc[['now','short','hist','gru','pre','rand']]
for ix,(k,c,label) in enumerate([('level',blue,'水平'),('delta',orange,'增量')]):
 yy=np.arange(5,-1,-1)+(.16 if ix==0 else -.16)
 bx.barh(yy,v[k],.25,color=c,label=label)
 for x,y in zip(v[k],yy):bx.text(x+.006,y,f'{x:.3f}',va='center',fontsize=8)
bx.set_yticks(range(6),['同构随机特征','Chronos-2','GRU','显式长历史','最近五分钟','当前边界'])
bx.set_xlabel('同段排温平均绝对误差 / ℃',labelpad=7);bx.set_ylim(-.53,5.55)
bx.set_xlim(0,.485)
title(bx,'B    三轮时间回放中的水平与增量误差')
bx.legend(ncol=2,frameon=False,loc='lower right',bbox_to_anchor=(1,1.17),fontsize=9)
col=['avg','rob','dyn','loc','system','balanced']
idx=['hold','jump','joint','local']
z=p[((p.amplitude==1)&(p.pattern!='local'))|((p.amplitude==4)&(p.pattern=='local'))].pivot(index='pattern',columns='method',values='at5').loc[idx,col].to_numpy()
cx.imshow(z,cmap=mc.LinearSegmentedColormap.from_list('ink',['#f0f5f7','#87c1c8','#134e6d']),vmin=0,vmax=1,aspect='auto')
for (i,j),val in np.ndenumerate(z):
 cx.text(j,i,f'{val*100:.1f}%',ha='center',va='center',color='white' if val>.73 else '#0c334b',fontsize=11,fontweight='bold' if val==z[i].max() else 'normal')
cx.set_xticks(np.arange(len(col)),['均温水平','八支残差中位数','均温增量','局部偏差','全通道最大值','分组分位数合成'])
cx.set_yticks(range(4),['持续共同偏移','瞬时共同突变','温度转速压力联动','单支持续偏移'])
cx.tick_params(length=0,pad=6)
cx.set_xticks(np.arange(.5,5.5,1),minor=True);cx.set_yticks(np.arange(.5,3.5,1),minor=True);cx.tick_params(which='minor',length=0);cx.grid(which='minor',color='white',linewidth=2)
title(cx,'C    同段回放中各判据的受控偏移越限比例（将各判据的评价背景越限统一至 5%）')
fig.text(.118,.032,'共同温度偏移为 ±1 ℃，单支偏移为 ±4 ℃。联动试验还包括反向的 10 r/min 转速变化和 1 kPa 压力变化。结果用于离线比较，不能解释为现场故障检出率。',fontsize=9,color='#47677a')
fig.savefig(P/'evidence.png',dpi=166)
fig.savefig(P/'evidence.pdf',metadata={'CreationDate':None,'ModDate':None})
