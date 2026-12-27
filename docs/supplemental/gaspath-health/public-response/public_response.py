"""Reproduce the two matched regressions for Appendix B from public data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
def inputs(g, history, cols, y, lag):
    i=np.asarray(history)
    x=g[cols].to_numpy(dtype=float)
    xx=np.column_stack([x[i-p] for p in (0,*lag)])
    target=g[y].to_numpy(float)[i]
    assert np.isfinite(xx).all() and np.isfinite(target).all()
    return xx,target
def micro(g):
    assert (np.diff(g.time)>0).all()
    return inputs(g,np.arange(60,len(g)),['input_voltage'],'el_power',[1,2,4,8,16,32,60])
def plant(g):
    h=g.Hour_Time.str.replace('H','').astype(int).values
    t=g['Gas fuel fired hours'].to_numpy()
    link=(np.diff(g.index)==1)&(np.diff(h)%24==1)&(np.diff(t)==1)
    valid=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(link,3).all(1))+3
    return inputs(g,valid,['Compressor inlet air temp. (T1)','Gas fuel flow','Gas fuel pressure 1','Frequency'],'Real power',[1,2,3])
def compare(sample,train,cal,test,dim):
    x,y=train;z,q=cal;a,b=test
    assert min(len(q),len(b))>0
    curves=[]
    rows=[]
    for name,k in [('current',dim),('history',x.shape[1])]:
        model=make_pipeline(StandardScaler(),Ridge(alpha=1.0,solver='svd'))
        model.fit(x[:,:k],y)
        threshold=np.quantile(abs(q-model.predict(z[:,:k])),.99)
        r=b-model.predict(a[:,:k])
        base=np.abs(r)
        amp=float(np.std(y))
        row=dict(sample=sample,regressor=name,train=len(y),calibration=len(q),test=len(b),
                 mae=base.mean(),threshold=threshold,exceed=np.mean(base>threshold),scale=amp)
        for tag,w in [('fixed',np.ones(len(r))),('growing',np.linspace(0,1,len(r)))]:
            vals=[]
            for sign in (-1,1):
                hit=abs(r+sign*amp*w)
                lab=np.repeat([0,1],len(r))
                vals.append(roc_auc_score(lab,np.r_[base,hit]))
            row[tag]=np.mean(vals)
        rows.append(row)
        curves.append(np.sort(base/amp))
    return rows,curves
def plot(out,plotdata):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    available={x.name for x in fontManager.ttflist}
    cn=next(f for f in ['SimSun','Noto Serif CJK SC','Source Han Serif SC','Microsoft YaHei'] if f in available)
    plt.rcParams.update({'font.family':['Times New Roman',cn],'pdf.fonttype':42,
                         'font.size':9.2,'axes.unicode_minus':False,'axes.linewidth':.6})
    f,axs=plt.subplots(1,3,figsize=(6.1,2.52),sharey=True)
    f.subplots_adjust(left=.085,right=.99,top=.88,bottom=.34,wspace=.14)
    for ax,(sample,dist),title in zip(axs,plotdata,['(a) UCI-MGT 4','(b) UCI-MGT 22','(c) Independent']):
        for x,color,ls,cap in zip(dist,['#1a486d','#a44a23'],['-','--'],['同期输入','同期输入与历史输入']):
            ax.step(np.r_[0,x],np.arange(len(x)+1)/len(x),where='post',
                    lw=1.25,color=color,ls=ls,label=cap)
        ax.set_xlim(0,max(v[-1] for v in dist)*1.02)
        ax.set_ylim(0,1.025)
        ax.set_title(title,fontsize=9.8,pad=6)
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(length=2.2,pad=2)
        ax.set_yticks(np.arange(6)/5)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4,steps=[1,2,2.5,5,10],prune='upper'))
        ax.grid(axis='y',lw=.5,alpha=.35)
    axs[0].set_ylabel('累积比例',labelpad=3)
    f.text(.5,.145,'功率绝对误差与训练集功率标准差之比',ha='center',fontsize=9.6)
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,
             frameon=False,handlelength=2.8,bbox_to_anchor=(.5,-.043))
    f.savefig(out,bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(f)

def main(data,figure):
    micro_root=next(data.glob("UCI_MGT_EE*"))
    xls=next(data.glob("Independent_GasTurbine*/*Turbine.xlsx"))
    train=[micro(pd.read_csv(micro_root/'train'/f'ex_{n}.csv')) for n in [1,9,20,21,23,24]]
    train=tuple(np.concatenate(x) for x in zip(*train))
    results=[];plotdata=[]
    for tag in [4,22]:
        sample='UCI-MGT '+str(tag)
        xx,yy=micro(pd.read_csv(micro_root/'test'/f'ex_{tag}.csv'))
        n=int(len(yy)*.4)
        r,c=compare(sample,train,(xx[:n],yy[:n]),(xx[n:],yy[n:]),1)
        results.extend(r);plotdata.append((sample,c))
    g=pd.read_excel(xls,sheet_name="Filtered")
    assert len(g)==2946
    g=g.loc[(g["Gas fuel flow"]>0)&(g["Real power"]>0)]
    assert len(g)==2694
    a,b=int(.7*len(g)),int(.85*len(g))
    s='Independent'
    r,c=compare(s,plant(g.iloc[:a]),plant(g.iloc[a:b]),plant(g.iloc[b:]),4)
    results.extend(r);plotdata.append((s,c))
    df=pd.DataFrame(results)
    assert df.groupby('sample').test.nunique().max()==1
    print(df.round(5).to_string(index=False))
    df.to_csv(HERE/'public_response.csv',index=False)
    plot(figure,plotdata)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--figure',type=Path,default=HERE/'public-response.pdf')
    args=p.parse_args()
    main(args.data,args.figure)
