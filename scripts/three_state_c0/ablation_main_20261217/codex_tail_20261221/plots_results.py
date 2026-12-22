from pathlib import Path
import os,glob,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import h5py
P=Path(__file__).resolve().parent
os.chdir(P)
F=next(P.parents[3].glob('2-*/Yet-*/figures'))
import pandas as pd,numpy as np
x=pd.read_csv('audit_cross.csv')
u=pd.read_csv('audit_units.csv').groupby(['ds','unit']).mean().reset_index()
a=x.groupby(['ds','model']).mean().unstack()
c=pd.read_csv('audit_channel.csv').groupby(['ds','rule']).mean().unstack()
l=pd.read_csv('audit_loo.csv')

plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10.2,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','axes.axisbelow':True})
blue='#185383';red='#b44e25';green='#207462'
nc='DS01 DS02 DS03 DS04 DS05 DS06 DS07 DS08a DS08c'.split()
ag='HPT HPC HPTLPT LPCHPC ALL'.split()
def save(f,name):
 f.savefig(F/('evidence-'+name+'.pdf'),bbox_inches='tight',pad_inches=.05);plt.close(f)
def bars(ax,labels,values,ylab,legend=True,rotate=0):
 t=np.arange(len(labels))
 for j,(key,y) in enumerate(values.items()):
  ax.bar(t+(j-(len(values)-1)/2)*.24,y,width=.22,color=[blue,red,green][j],label=key)
 ax.set_xticks(t,labels,rotation=rotate);ax.grid(axis='y',color='.87',lw=.6);ax.set_ylabel(ylab)
 if legend:ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False,ncol=len(values),handlelength=1.3)
fig,ax=plt.subplots(2,1,figsize=(6.1,4.7),layout='constrained')
for j,(k,title) in enumerate([('fixed','固定测试机组'),('held','当折留出机组')]):
 p=l[l.group==k].groupby('unit').mean(numeric_only=True)
 bars(ax[j],['u'+str(i) for i in p.index],{s:p[m]*100 for m,s in [('fpr','误报率'),('early','早段检出率'),('late','晚段检出率')]},'比例 / %',not j)
 ax[j].set_ylim(0,105);ax[j].set_xlabel('（'+['a','b'][j]+'）'+title+'，横轴为建模时移除的机组')
save(fig,'loo')
fig,ax=plt.subplots(1,2,figsize=(6.2,3.8),width_ratios=[1,1],layout='constrained')
for j,ds in enumerate([nc,ag]):
 for i,d in enumerate(ds):
  v=u.loc[u.ds==d,'fpr'].values*100
  ax[j].hlines(i,min(v),max(v),color='#93acbe',lw=1.3)
  ax[j].scatter(v,np.full(len(v),i),s=16,color=blue,alpha=.72)
  ax[j].scatter(np.median(v),i,s=32,color=red,marker='D',zorder=4)
 ax[j].axvline(1,linestyle='--',color='0.35',lw=1)
 ax[j].set_yticks(range(len(ds)),ds);ax[j].set_ylim(len(ds)-.5,-.5);ax[j].grid(axis='x',color='.86',lw=.6)
 ax[j].set_xlabel(['（a）N-CMAPSS 误报率 / %','（b）AGTF30 误报率 / %'][j]);ax[j].set_xlim(0,[10.6,5][j])
save(fig,'fpr')
fig,ax=plt.subplots(2,1,figsize=(6.2,4.7),layout='constrained')
for j,m in enumerate(['rec','fpr']):
 bars(ax[j],ag,{label:100*c.loc[ag,(m,k)] for k,label in [('max','最大值'),('top3','前三通道均值'),('all','全通道均值')]},['召回率 / %','误报率 / %'][j],not j)
save(fig,'channel')
fig,ax=plt.subplots(2,2,figsize=(6.15,4.55),layout='constrained')
for j,d in enumerate(['DS02','DS04','HPTLPT','ALL']):
 b=ax.flat[j]
 for model,key,color,mark in [('full','完整模型',blue,'o'),('cnn','CNN-AE',red,'^')]:
  vals=x[(x.ds==d)&(x.model==model)][['e1','e3','e5']].values*100
  b.plot([1,3,5],vals.mean(0),marker=mark,color=color,label=key,ms=5,lw=1.3,ls='-' if model=='full' else '--')
 b.set_xticks([1,3,5]);b.set_ylim(0,[30,7,70,70][j]);b.set_title('（'+'abcd'[j]+'）'+d,fontsize=10);b.grid(axis='y',lw=.5,color='.85')
 if j%2==0:b.set_ylabel('早段检出率 / %')
 if j>=2:b.set_xlabel('误报率上限 / %')
 if j==0:b.legend(frameon=False,fontsize=9,loc='upper left')
save(fig,'stage')
fig,ax=plt.subplots(1,2,figsize=(6.25,4.0),layout='constrained')
for j,ds in enumerate([nc,ag]):
 for i,d in enumerate(ds):
  y=x[x.ds==d].pivot(index='seed',columns='model',values='score')
  v=y['full']-y['cnn']
  ax[j].hlines(i,min(v),max(v),color='#849db0',lw=1)
  ax[j].scatter(v,[i]*len(v),facecolors='none',edgecolors=blue,s=26)
  ax[j].scatter(v.mean(),i,color=red,s=22,marker='D',zorder=3)
 ax[j].set_yticks(range(len(ds)),ds);ax[j].set_ylim(len(ds)-.5,-.5)
 ax[j].axvline(0,color='.25',lw=.8,ls='--');ax[j].grid(axis='x',lw=.6,color='.85')
 ax[j].set_xlabel(['（a）N-CMAPSS 得分差','（b）AGTF30 得分差'][j]);ax[j].xaxis.set_major_locator(mt.MaxNLocator(5))
save(fig,'seed')

from matplotlib.patches import Rectangle
fig,ax=plt.subplots(2,1,figsize=(6.1,5.1),layout='constrained')
with h5py.File(glob.glob('D:/Development/paper/data/main/N-CMAPSS/data_set/N-CMAPSS_DS02*')[0]) as h:
 for part in ('dev','test'):
  arr=h['A_'+part][:]
  for id in np.unique(arr[:,0]).astype(int):
   ix=np.where(arr[:,0]==id)[0]; w=h['W_'+part][ix[0]:ix[-1]+1,:2].astype(np.float32)
   j=int(id in [11,14,15,20]);tt=np.arange(59,len(w)-2,60)
   tt=tt[tt>=60] if j else tt[arr[ix[tt+1],1]<3]
   alt,mach=np.stack([w[t-59:t+1].mean(0) for t in tt]).T
   ax[j].scatter(alt/1000,mach,s=1.6 if j else 5,c=blue,alpha=.32 if j else .6,lw=0,rasterized=True)
for j,b in enumerate(ax):
 b.add_patch(Rectangle((22,.6),2,.05,fill=False,edgecolor=red,lw=1.4));b.axvline(29,color=green,lw=1.3,ls='--')
 b.axvspan(29,40,color=green,alpha=.075)
 b.set_xlim(-1,40);b.set_ylim(0,1.0);b.set_ylabel('马赫数');b.set_xlabel('飞行高度 / 千英尺');b.grid(axis='y',color='.87',lw=.45)
 b.set_title(['（a）建模机组的健康候选窗口','（b）测试机组的全寿命窗口'][j],fontsize=10)
save(fig,'region')

import json
raw=[json.loads(line) for line in open('trace42/batches.jsonl')]
fwd=[r for r in raw if r['epoch']==69 and r['stage']=='forward']
assert len(fwd)==24 and fwd[-1]['bad']==['exp_lv','kl','loss']
fig,axes=plt.subplots(2,1,figsize=(6,4.35),layout='constrained')
for j,(b,pairs) in enumerate(zip(axes,[[('x','标准化输入'),('h','编码表征'),('mu','隐变量均值')],[('recon','重构损失'),('kl','KL 散度'),('loss','总损失')]])):
 for ix,(key,label) in enumerate(pairs):
  v=np.array([r['absmax'][key] for r in fwd]);mask=np.isfinite(v)
  b.plot(np.arange(1,25)[mask],np.log10(v[mask]),marker=['o','s','^'][ix],color=[blue,red,green][ix],ms=3,linestyle=['-','--','-.'][ix],lw=1,label=label)
 b.set_xlim(.7,24.3);b.set_xticks([1,4,8,12,16,20,24]);b.set_xlabel('第 69 轮内的批次序号')
 b.set_ylabel(['绝对值上限的常用对数','损失项的常用对数'][j]);b.grid(axis='y',color='.86',lw=.6)
 b.legend(frameon=False,loc='upper left',ncol=3,fontsize=9,handletextpad=.4,columnspacing=1.1)
 b.margins(y=.16)
save(fig,'stability')

