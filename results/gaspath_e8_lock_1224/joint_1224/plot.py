import matplotlib.pyplot as plt,numpy as np,pandas as pd
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b5c3c9','text.color':'#19384a','xtick.color':'#19384a','ytick.color':'#19384a'})
d=pd.read_csv('combination.csv')
fig,ax=plt.subplots(1,2,figsize=(11,5))
for a,f in zip(ax,['DS02','DS04']):
 q=d[d.family.eq(f)]
 a.axvspan(0,10,color='#e2f3ee');a.axvline(10,color='#5eaf99',ls='--')
 a.set_yticks([0,1,2,3],[str(i)+' 号' for i in sorted(q.unit.unique())])
 for i,(k,c,label) in enumerate([('vote','#4976a1','联合模型投票'),('sensor-aux','#b16720','温压趋势'),('sensor-either','#006857','任一路径触发')]):
  z=q[q.method==k].sort_values('unit')
  ypos=np.arange(4)+.21*(i-1)
  a.scatter(z.delay.clip(upper=90),ypos,s=35,c=c,label=label,zorder=3)
  for x,y,n in zip(z.delay,ypos,z.false_flights):
   a.text(min(x,90)+2,y,('未检出' if not np.isfinite(x) else '%.1f'%x)+(' *' if n else ''),va='center',fontsize=8,color=c)
 a.set_title(f,weight='bold',loc='left')
 a.set_xlim(0,109);a.set_xticks(range(0,101,20));a.set_ylim(3.55,-.55);a.set_axisbelow(True);a.grid(axis='y',color='#e5eaed');a.tick_params(length=0)
 a.set_xlabel('退化开始后累计运行时间（小时）')
fig.subplots_adjust(top=.755,left=.075,right=.98,bottom=.19,wspace=.21)
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.055,.90),ncol=3,frameon=False)
fig.text(.065,.925,'逐机组首次报警时间与健康期误报',fontsize=15,weight='bold')
fig.text(.065,.045,'绿色区域表示退化后 10 小时。星号表示健康期已有误报。前 5 个航班统一用于投运校正，不参与评价。标为未检出的点仅作示意。',fontsize=9)
fig.savefig('delay.pdf');fig.savefig('delay.png',dpi=170);fig.savefig('preview.png',dpi=72)