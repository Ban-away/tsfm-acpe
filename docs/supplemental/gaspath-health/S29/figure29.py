"""Create the comparison figure from release tables only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
import pandas as pd,numpy as np
p=Path(__file__).parent
families={f.name for f in fm.fontManager.ttflist}
cn=next((x for x in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','SimSun') if x in families),'sans-serif')
ink='#173449';muted='#465f70';line='#d6dfe5'
plt.rcParams.update({'font.family':cn,'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':ink})
a=pd.read_csv(p/'score.csv').query("path=='P' and cohort=='late'").set_index('method')
a=a.rename(columns=dict(mae96='mae',both_lo='low',both_hi='high')).loc[['fixed','ridge','query','plain','standalone']]
b=pd.read_csv(p/'pairlevel.csv').set_index('method').loc[['linear','thermal','chronos','history','history_c2']]
tags=[['原预测与固定门限','原预测与条件门限','末层状态查询','基座预测与轻量校正','同类小网络去掉基座'],
      ['功率与入口差值','差值与多尺度功率响应','差值与基座预测','差值、功率响应及前史','前一项加入基座预测']]
fig=plt.figure(figsize=(11.6,7.85),facecolor='white')
for k,(data,lab,bottom,title,sub) in enumerate([(a,tags[0],.592,'(a)   变负荷期间的排温增量','13,210 个窗口，42 段。响应期只读取实发功率，八支温度在 96 秒内同步线性偏移 2 ℃。'),
  (b,tags[1],.165,'(b)   相隔 320 秒的排温水平差','17,598 对可比窗口，38 段。前窗保持原样，后窗八支温度在全窗共同偏移 2 ℃。')]):
 top=bottom+.247
 fig.text(.028,top+.109,title,fontsize=13.1,fontweight='bold',va='center')
 fig.text(.028,top+.069,sub,fontsize=10,color=muted,va='center')
 fig.add_artist(Line2D([.028,.973],[top+.041,top+.041],color='#b7c8d1',linewidth=.9,transform=fig.transFigure))
 fig.text(.028,top+.015,'比较方法',color=muted,fontsize=10,va='center')
 for j,(left,metric,hue,head) in enumerate(zip([.247,.503,.76],['mae','background','both'],['#285374','#a4522b','#09786e'],['平均绝对误差 / ℃','原记录报警比例 / %','双向均能提示的比例 / %'])):
  x=fig.add_axes([left,bottom,.159,.247])
  fig.text(left+.082,top+.015,head,ha='center',color=muted,fontsize=10,va='center')
  stop=[[1.4,6,60],[.5,2.5,100]][k][j];ticks=[[np.arange(0,1.3,.4),[0,2,4,6],[0,20,40,60]],[[0,.15,.3,.45],[0,.8,1.6,2.4],[0,25,50,75,100]]][k][j]
  x.set(xlim=(0,stop),ylim=(4.5,-.5),yticks=[],xticks=ticks)
  for s in x.spines.values():s.set_visible(False)
  x.grid(axis='x',color=line,linewidth=.66)
  x.tick_params(axis='x',labelsize=9,length=0,pad=3)
  for i,(_,row) in enumerate(data.iterrows()):
   v=row[metric]*(1 if j==0 else 100)
   if j==0:fig.text(.028,bottom+.247*(4.5-i)/5,lab[i],ha='left',va='center',fontsize=10.4)
   x.plot([0,stop],[i,i],color='#e9eef1',lw=1,zorder=1)
   if j==2:x.plot([row.low*100,row.high*100],[i,i],lw=2.3,color='#83b7b1',solid_capstyle='round',zorder=3)
   x.scatter(v,i,s=49,color=hue,edgecolor='white',linewidth=.6,zorder=4,clip_on=False)
   x.text(1.307,i,(f'{v:.3f}' if j==0 else f'{v:.2f}'),transform=x.get_yaxis_transform(),ha='right',va='center',color=hue,fontsize=10)
fig.add_artist(Line2D([.028,.973],[.106,.106],color='#b7c8d1',linewidth=.9,transform=fig.transFigure))
fig.text(.028,.071,'各运行段等权。双向提示要求原记录未报警，分别施加正负偏移后均能正确提示。绿色横线为按段重抽样的 95% 区间。',color=muted,fontsize=9.6)
fig.text(.028,.036,'两组的样本和偏移方式不同，只在组内比较。原记录没有完整的故障标签，报警比例不代表误报率。',color=muted,fontsize=9.6)
for ext in ('pdf','png'):fig.savefig(p/('results.'+ext),dpi=170,bbox_inches='tight',pad_inches=.12)
