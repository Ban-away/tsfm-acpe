from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
p=Path(__file__).parent
ink='#16354b';gold='#AD592E';muted='#547084';teal='#007B77'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'font.size':10,'text.color':ink,'axes.titlecolor':ink,'axes.unicode_minus':False,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink})
df=pd.read_csv(p/'paired.csv')
df=df[(df.scheme=='main')&(df.model=='triple')&(df.group=='all')&df.ref.isin(['power','physics'])]
fig=plt.figure(figsize=(11.6,4.35))
fig.text(.032,.896,'功率加权对各项排温误差的影响',size=16,weight='bold')
fig.text(.033,.817,'圆点表示运行段等权的 MAE 差值，横线为按段配对重抽样的 95% 区间。差值小于零表示功率加权的误差较低。',color=muted)
for j,h in enumerate([32,96]):
 ax=fig.add_axes([.126+.492*j,.237,.344,.445])
 ax.set_title(['32 秒    481 次调节，40 段','96 秒    189 次调节，32 段'][j],loc='left',pad=10,fontsize=11.5,weight='bold')
 ax.axvline(0,color='#869cad',lw=1,ls='--')
 for k,target in enumerate(['mean','local','probe']):
  for r,key in enumerate(['physics','power']):
   x=df[(df.seconds==h)&(df.target==target)&(df.ref==key)].iloc[0]
   y=2-k+.135-r*.27
   col=[teal,gold][r]
   ax.hlines(y,x.low,x.high,color=col,lw=2)
   ax.scatter(x.delta,y,color=col,s=42,zorder=3)
 ax.set_yticks([2,1,0],['截面均温','局部温差','逐支排温'])
 ax.set_xlim(-.135,.059);ax.set_xticks([-.12,-.08,-.04,0,.04])
 ax.set_ylim(-.45,2.45)
 ax.set_xlabel('误差差值 / ℃')
 ax.spines[['left','right','top']].set_visible(False);ax.spines['bottom'].set_color('#bccbd2')
 ax.tick_params(axis='y',length=0);ax.set_axisbelow(True);ax.grid(axis='x',color='#e4eaee')
fig.text(.25,.041,'●   功率加权减物理特征岭回归',color=teal)
fig.text(.538,.041,'●   功率加权减原始组注意力',color=gold)
fig.savefig(p/'error.png',dpi=180)
plt.close(fig)
