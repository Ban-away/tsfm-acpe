"""Functional diagram of the two branches. No enterprise examples needed."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
p=Path(__file__).parent
families={f.name for f in fm.fontManager.ttflist}
cn=next((x for x in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','SimSun') if x in families),'sans-serif')
plt.rcParams.update({'font.family':cn,'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False,'mathtext.fontset':'stix'})
fig,ax=plt.subplots(figsize=(12.3,5.25));ax.set(xlim=(0,12.3),ylim=(0,5.25));ax.axis('off');fig.subplots_adjust(0,0,1,1)
a,b,c,t='#24608a','#08776e','#aa4b22','#213a49'
def node(x,y,w,h,body,col=a,bg='#f4f8fc',fs=10.6):
 ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.005,rounding_size=0.055',fc=bg,ec=col,lw=1.1))
 ax.text(x,y,body,ha='center',va='center',color=t,fontsize=fs,linespacing=1.5)
def link(points,col=a):
 if len(points)>2:ax.plot(*zip(*points[:-1]),color=col,lw=1.15)
 ax.add_patch(FancyArrowPatch(*points[-2:],arrowstyle='-|>',mutation_scale=12,color=col,shrinkA=0,shrinkB=1,lw=1.15))
def label(x,y,s,col,size=10):ax.text(x,y,s,ha='left',va='center',color=col,fontsize=size)
label(.15,4.96,'温差参考值   /   冻结的 Chronos-2 预测路径',a,12)
node(1.11,4.12,1.98,.94,'64 秒前史\n截至块末的实发功率')
node(3.66,4.12,2.1,.94,'时间与组注意力\n末层交互状态 $H$')
node(6.3,4.12,2.06,.94,'末层前馈残差块\n归一化与预测头')
node(8.7,4.12,1.68,.94,'温差增量预测\n'+r'$\widehat{\Delta d_i}$')
node(11.04,4.12,1.82,.94,'温差增量残差\n'+r'$e_i=\Delta d_i-\widehat{\Delta d_i}$',c,'#fff6ee')
for l,r in [(2.1,2.61),(4.71,5.27),(7.33,7.86),(9.54,10.13)]:link([(l,4.12),(r,4.12)])
node(8.7,2.88,1.68,.66,'本块实测温差增量',c,'#fff6ee',9.9)
link([(9.54,2.88),(10.53,2.88),(10.53,3.65)],c)
link([(11.56,3.65),(11.56,1.47)],c)
link([(10.96,3.65),(10.96,2.24),(1.24,2.24),(1.24,1.47)],c)
label(.15,2.9,'条件尺度   /   独立读出',b,11.8)
label(6.07,2.43,'仅传入其余七支的残差',c,9.3)
node(1.24,1.0,2.24,.94,'七支残差再减均值\n消去目标支路的影响',b,'#eff8f5')
node(4.09,1,2.32,.94,'七支信息汇总\n等权或学习权重',b,'#eff8f5')
node(6.74,1,1.97,.94,'分支内残差相加\n'+r'$H_i+\Delta H_i$',b,'#eff8f5')
node(9.02,1,1.72,.94,'共享前馈残差块\n归一化与尺度头',b,'#eff8f5',10.2)
node(11.49,1,1.38,.94,'局部评分\n'+r'$|e_i|/s_i$',c,'#fff6ee')
for l,r in [(2.36,2.93),(5.25,5.755),(7.725,8.16),(9.88,10.80)]:link([(l,1),(r,1)],b)
label(10.24,1.21,'$s_i$',b,12)
ax.plot([4.09,4.09],[2.12,2.35],color='white',lw=5,zorder=3)
ax.plot([4.09,4.09],[3.65,1.86],color=b,lw=1.15,zorder=4)
link([(4.09,1.86),(4.09,1.47)],b);link([(4.09,1.86),(6.74,1.86),(6.74,1.47)],b)
ax.plot(4.09,1.86,'o',color=b,ms=4)
label(4.25,3.04,'复制隐藏状态 $H$，不改动预测',b,9.6)
label(.14,.20,'逐支分别计算。原预测不读取本块实测温差，尺度分支不更新原预测。两个分块和八个测点的最大评分用于局部报警。',t,9.6)
for ext in ['png','pdf']:fig.savefig(p/('structure.'+ext),dpi=142,facecolor='white',bbox_inches='tight',pad_inches=.05)
