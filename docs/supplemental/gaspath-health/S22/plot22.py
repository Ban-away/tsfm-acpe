from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'font.size':10,'text.color':'#193347','axes.titlecolor':'#193347','axes.unicode_minus':False,'axes.labelcolor':'#193347','xtick.color':'#41586A','ytick.color':'#41586A'})
p=Path(__file__).parent
def read(n):
 with open(p/(n+'.csv'),encoding='utf-8') as f:return list(csv.DictReader(f))
fig=plt.figure(figsize=(12,6.6))
fig.subplots_adjust(left=.075,right=.965,top=.845,bottom=.15,wspace=.31,hspace=.74)
gs=fig.add_gridspec(2,4)
fig.text(.033,.93,'燃机变负荷过程中的气路响应与排温监测',size=16,weight='bold')
fig.text(.965,.933,'96 秒观察组    /    后期 57 次调节，19 个运行段',ha='right',size=10)
def style(ax,title):
 ax.spines[['right','top']].set_visible(False)
 ax.spines[['bottom','left']].set_color('#a0b1bb')
 ax.set_title(title,loc='left',size=11,pad=10,weight='bold')
 ax.grid(axis='y',color='#dfe6ea',lw=.6);ax.set_axisbelow(True)
ax=fig.add_subplot(gs[0,:2]);style(ax,'(a)   各运行段相对响应的中位数')
for key,name,col in [('speed','折合转速','#244e82'),('pressure','出口压力','#af6b24'),('temperature','截面均温','#08877c')]:
 a=[float(r['median']) for r in read('relative') if r['period']=='late' and r['output']==key]
 ax.plot(a,color=col,label=name,lw=2)
ax.axhline(.5,lw=.7,ls='--',color='#768d9f')
ax.set(xlabel='调节后时间 / s',ylabel='相对末段增量',xlim=(0,95),xticks=[0,16,32,48,64,80,95])
ax.legend(frameon=False,ncol=3,loc='lower right',fontsize=9)
cmap=LinearSegmentedColormap.from_list('contrast',['#9c5728','#fcfcf8','#217477'])
for i,(key,t) in enumerate([('fit','(b)   拟合期温差相关性'),('late','(c)   后期温差相关性')]):
 ax=fig.add_subplot(gs[0,i+2]);ax.set_title(t,fontsize=11,weight='bold',pad=10)
 a=np.eye(8)
 for r in read('correlation'):
  if r['h']=='96' and r['period']==key:
   u,v=int(r['i'])-1,int(r['j'])-1;a[u,v]=a[v,u]=float(r['correlation'])
 im=ax.imshow(a,cmap=cmap,vmin=-1,vmax=1)
 for z in [ax.set_xticks,ax.set_yticks]:z(range(8),range(1,9))
 ax.tick_params(length=0,labelsize=8);ax.spines[:].set_visible(False)
 if i:fig.colorbar(im,ax=ax,ticks=[-1,0,1],fraction=.05,pad=.05)
ax=fig.add_subplot(gs[1,:2]);style(ax,'(d)   不同方法的逐支排温平均绝对误差')
for key,name,col in [('physics','物理回归','#8597a8'),('multi_power0','原始注意力','#244e82'),('triple0','功率键加权','#08877c')]:
 a=[float(r['mae']) for r in read('control_probes') if r['seconds']=='96' and r['model']==key]
 ax.bar(np.arange(1,9)+.24*(['physics','multi_power0','triple0'].index(key)-1),a,width=.225,color=col,label=name)
ax.set(xlabel='测点序号',ylabel='平均绝对误差 / ℃',xticks=range(1,9),ylim=(0,1.93))
ax.legend(ncol=3,frameon=False,fontsize=9)
ax=fig.add_subplot(gs[1,2:]);style(ax,'(e)   调节开始时出现 2 ℃ 偏移的完整确认率')
for j,(key,name,col) in enumerate([('common','八支共同变化','#244e82'),('single','单支变化','#08877c'),('mixed','共同与单支叠加','#c78337')]):
 a=[100*float(r['exact']) for r in read('joint_alert') if r['model']=='triple0' and float(r['cap'])==.2 and r['onset']=='0' and r['target']==key]
 ax.bar(np.arange(4)+.24*(j-1),a,width=.225,color=col,label=name)
ax.set_xticks(range(4),['阶跃','4 秒','16 秒','96 秒']);ax.set(ylabel='完整确认率 / %',xlabel='偏移形成时长',ylim=(0,124),yticks=[0,25,50,75,100])
ax.legend(ncol=3,frameon=False,fontsize=8.5,loc='upper right')
fig.text(.035,.031,'测点序号只表示列顺序。温差相关系数由各支相对截面均温的变化计算。完整确认率来自受控测量偏移回放，不能等同于真实故障检出率。',size=9,color='#4c6676')
fig.savefig(p/'response.png',dpi=150)
