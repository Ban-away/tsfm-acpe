from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import pandas as pd,numpy as np
p=Path(__file__).parent
families={f.name for f in fm.fontManager.ttflist}
cn=next((x for x in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','SimSun') if x in families),'sans-serif')
plt.rcParams.update({'font.family':cn,'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.labelcolor':'#233849','text.color':'#233849','xtick.color':'#496074','ytick.color':'#233849'})
s=pd.read_csv(p/'scores.csv').query("fold==2 and horizon==96").set_index('method')
v=pd.read_csv(p/'alarms.csv').query("task=='single'").set_index('method')
names=['native','load','shaft','coupled','lag9','split','residual','commonNP','commonP','old_combined']
labels=['原基座，已知功率','去掉轴系和压力前史','同期转速和压力，无功率','同期功率、转速和压力','转速和压力错开 9 秒','四个时间尺度分量并列','均温和温差同时校正','只校正均温，含同期机械量','只校正均温，仅已知功率','前期回归与基座组合']
fig,axes=plt.subplots(1,3,figsize=(11.4,4.7))
fig.subplots_adjust(left=.245,right=.99,top=.88,bottom=.15,wspace=.18)
for ax,(val,title,lim) in zip(axes,[(s['mean'],'(a)  截面均温误差 / ℃',4.0),(s.local,'(b)  局部温差误差 / ℃',1.0),(100*v.exact,'(c)  单支 2 ℃ 准确定位 / %',65)]):
 y=np.arange(len(names))[::-1];z=val.loc[names].values
 ax.set_xlim(0,lim);ax.set_ylim(-.6,len(y)-.38)
 colors=['#17638e']*6+['#b65830']*3+['#647584']
 ax.barh(y,z,height=.49,color=colors)
 for i,a in zip(y,z):ax.text(a+.018*lim,i,format(a,'.1f' if lim>10 else '.3f'),va='center',fontsize=9)
 ax.set_yticks(y,labels if ax is axes[0] else ['']*len(y));ax.tick_params(axis='y',length=0,pad=8)
 ax.spines[['left','top','right']].set_visible(False)
 ax.spines['bottom'].set_color('#99aab5')
 ax.set_title(title,pad=10,loc='left',fontsize=10.6)
fig.text(.243,.024,'前两图为第 96 秒结束时的分块平均绝对误差。右图使用两个读出块，门限在校准期分别确定。各运行段等权。',fontsize=9,color='#496074')
for e in ('pdf','png'):fig.savefig(p/('results.'+e),dpi=142,facecolor='white',bbox_inches='tight',pad_inches=.1)
