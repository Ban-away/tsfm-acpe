"""Plot aggregate statistics only. Requires Matplotlib and a CJK font."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'font.size':10,'text.color':'#193347','axes.titlecolor':'#193347','axes.unicode_minus':False})
here=Path(__file__).parent
def read(name,**kw):
 with (here/name).open(encoding='utf-8') as f:
  return {r['method']:r for r in csv.DictReader(f) if all(r[k]==v for k,v in kw.items())}
bg=read('Bbackground.csv',budget='one',subset='all')
re=read('Bresponse.csv',budget='one',subset='all',ramp_hours='72',amplitude='2')
labels=['固定首日温标','滚动均值','直接读取排温','受限更新','条件加权（20%）','严格投影','条件加权（严格投影）']
methods=['fixed','rolling','level','bounded','kernel20','strict','zeroKernel']
colors=['#8397a7','#8397a7','#345980','#117c77','#8397a7','#117c77','#8397a7']
fig,axs=plt.subplots(1,3,figsize=(10.8,4.0))
fig.subplots_adjust(left=.195,bottom=.15,right=.98,top=.81,wspace=.16)
fig.text(.019,.925,'不同基准更新方法的排温监测表现',weight='bold',size=14)
fig.text(.975,.925,'72 小时渐变 ±2 ℃，保持 72 小时',ha='right',size=10)
for j,(source,key,title,scale,limit) in enumerate([(bg,'mae','原记录平均绝对误差 / ℃',1,1),(re,'retained72','末端偏移保留比例 / %',100,100),(re,'plateau','保持期新增同向确认占比 / %',100,80)]):
 ax=axs[j];v=[float(source[m][key])*scale for m in methods]
 ax.set_title(title,fontsize=10.4,pad=10,loc='left')
 ax.set_xlim(0,limit*1.29);ax.set_ylim(6.6,-.6)
 for i,y in enumerate(v):
  ax.barh(i,limit,height=.48,color='#f1f4f6')
  ax.barh(i,y,height=.48,color=colors[i])
  ax.text(limit*1.27,i,format(y,'.3f' if j==0 else '.2f'),va='center',ha='right',fontsize=9)
  if not j:ax.text(-.06,i,labels[i],ha='right',va='center',fontsize=10)
 ax.axis('off')
fig.text(.019,.045,'原记录按 30 个运行段等权计算。偏移回放覆盖其中 16 段。各方法分别校准门限，确认占比不代表真实故障检出率。',color='#4c6676',size=9)
fig.savefig(here/'comparison.png',dpi=180,facecolor='white')
