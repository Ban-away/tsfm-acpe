from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import re
p=Path(__file__).parent
txt=(p/'audit_summary.txt').read_text(encoding='utf8')
rows=re.findall(r'^paired (32|96) (prior|quiet) (\d+) (\d+) ([^ ]+) \[ *([^ ]+) +([^\]]+)\]',txt,re.M)
assert len(rows)==4
navy='#183648';teal='#08796F';grey='#526B80';rust='#AC582E';white='#FFFFFF'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'font.size':10,'text.color':navy,'axes.titlecolor':navy,'axes.unicode_minus':False,'axes.labelcolor':navy,'xtick.color':grey,'ytick.color':navy})
fig=plt.figure(figsize=(11.4,4.0))
fig.text(.032,.898,'功率加权在什么情况下更有用？',fontsize=16,weight='bold')
fig.text(.033,.817,'比较相同读出下，功率键加权与原始组注意力的逐支排温平均绝对误差。差值小于零表示加权后误差更低。',color=grey,fontsize=10)
for j in range(2):
 ax=fig.add_axes([.16+.485*j,.28,.31,.40])
 ax.set_title(['32 秒观察组','96 秒观察组'][j],loc='left',pad=10,fontsize=11.5,weight='bold')
 ax.axvline(0,color='#9cabb6',lw=1,ls='--')
 for i,(_,tag,n,m,mean,lo,hi) in enumerate(rows[2*j:2*j+2]):
  avg=float(mean);a=float(lo);b=float(hi);y=1-i
  col=teal if tag=='prior' else grey
  ax.hlines(y,a,b,color=col,lw=2)
  ax.scatter(avg,y,color=col,s=58,zorder=3)
  ax.text(avg,y+.16,f'{avg:.3f}',color=col,ha='center',va='bottom',weight='bold',size=10)
 ax.set_yticks([1,0],['前 64 秒有调节','前 64 秒无调节'])
 ax.set_ylim(-.48,1.64)
 ax.set_xlabel('误差差值 / ℃')
 ax.set_xlim([(-.06,.02),(-.32,.08)][j])
 ax.set_xticks([[-.06,-.04,-.02,0,.02],[-.3,-.2,-.1,0,.05]][j])
 ax.spines[['left','right','top']].set_visible(False)
 ax.spines['bottom'].set_color('#a0b1bb');ax.tick_params(axis='y',length=0,pad=8)
fig.text(.034,.054,'按调节前给定功率极差是否超过 1 kW 分组。点为按运行段等权计算的均值，线段为配对重抽样 95% 区间。两幅图横轴范围不同。',color=grey,size=9)
fig.savefig(p/'history.png',dpi=170);plt.close(fig)

fig=plt.figure(figsize=(12,6.6));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,12);ax.set_ylim(0,6.6);ax.axis('off')
def box(x,y,w,h,t,u,col=navy,fill='#F1F5F8'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=0.07',lw=.95,edgecolor=col,facecolor=fill))
 ax.text(x+w/2,y+h*.68,t,ha='center',va='center',color=col,fontsize=11,weight='bold')
 ax.text(x+w/2,y+h*.29,u,ha='center',va='center',color=col,fontsize=9.4)
def arrow(x1,y1,x2,y2,col=grey):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,color=col,lw=1.15))
def path(x,y,col=grey):
 ax.plot(x[:-1],y[:-1],lw=1.15,color=col);arrow(x[-2],y[-2],x[-1],y[-1],col)
ax.text(.35,6.12,'拟议结构    连续调节过程的气路响应估计与监测',weight='bold',fontsize=16)
ax.text(11.57,6.13,'S23 研究设计  /  尚待验证',ha='right',color=grey,fontsize=10)
box(.34,4.22,2.25,1.07,'调节前的相同历史','功率、轴系、八支排温')
box(3.05,4.96,2.22,.84,'维持功率参照','保持调节前的功率水平')
box(3.05,3.69,2.22,.84,'实发功率路径','截至当前时段末')
path([2.59,2.81,2.81,3.05],[4.755,4.755,5.38,5.38])
path([2.59,2.81,2.81,3.05],[4.755,4.755,4.11,4.11])
box(5.80,4.96,2.4,.84,'Chronos-2 参照计算','保留前次调节的历史信息',teal,'#EAF6F3')
box(5.80,3.69,2.4,.84,'Chronos-2 实际路径','组注意力读取实发功率',teal,'#EAF6F3')
ax.text(7,4.74,'共享参数，分组隔离',ha='center',va='center',fontsize=9,color=teal)
arrow(5.27,5.38,5.8,5.38);arrow(5.27,4.11,5.8,4.11)
box(8.82,4.22,2.8,1.07,'参考响应估计','历史延续量 ＋ 本次增量',teal,'#EAF6F3')
path([8.2,8.48,8.48,8.82],[5.38,5.38,5,5])
path([8.2,8.48,8.48,8.82],[4.11,4.11,4.51,4.51])
box(.34,2,2.25,.98,'当前实测响应','转速、压力、八支排温',rust,'#FBF3EE')
box(3.05,2,2.22,.98,'实测与参考之差','先评分，再写入历史')
box(5.8,2,2.4,.98,'限制基准更新','整段保留初始参照')
box(8.82,2,2.8,.98,'分项健康监测','机械响应、共同排温、局部温差')
path([10.22,10.22,4.16,4.16],[4.22,3.34,3.34,2.98],teal)
arrow(2.59,2.49,3.05,2.49,rust);arrow(5.27,2.49,5.8,2.49);arrow(8.2,2.49,8.82,2.49)
path([1.465,1.465,10.22,10.22],[2,1.19,1.19,2],rust)
ax.text(5.87,1.33,'独立核查单支突变与分钟级持续偏移',ha='center',fontsize=10,color=rust)
ax.text(.35,.47,'维持功率路径是计算参照。两条路径的输出差描述模型对功率轨迹的敏感性，不能直接解释为燃机真实因果效应。',fontsize=9.7,color=grey)
fig.savefig(p/'design.png',dpi=145)
