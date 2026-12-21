from tail_queue import *
def once(text,marker,rep):
    assert text.count(marker)==1, marker
    return text.replace(marker,rep)
def build():
    check()
    src=(S/'p0_ncm.py').read_text()
    helper="""
def probe(stage, vals):
    with torch.no_grad():
        keys=list(vals)
        absmax=torch.stack([v.detach().abs().amax().float() for v in vals.values()]).cpu().tolist()
        row={'epoch':ep+1,'batch':bi//BS+1,'stage':stage,'absmax':dict(zip(keys,absmax))}
        if not all(np.isfinite(absmax)):
            row['window_indices']=idx.tolist()
            row['bad']=[k for k,x in zip(keys,absmax) if not np.isfinite(x)]
        with open(args.out_dir+'/batches.jsonl','a') as f:f.write(json.dumps(row)+chr(10))
        if 'bad' in row:
            log(str(row));sys.exit(3)
"""
    src=once(src,'for ep in range(EP):',helper+'\nfor ep in range(EP):')
    src=once(src,'            opt.zero_grad(); loss.backward()',"""            probe('forward',dict(x=ctxs,cond=conds,h=h,mu=mu,lv=lv,exp_lv=lv.exp(),xh=xh,recon=r,kl=kl,loss=loss))
            opt.zero_grad(); loss.backward()
            probe('backward',{pfx+k:p.grad for pfx,m in [('head.',head),('encoder.',pipe.model)] for k,p in m.named_parameters() if p.grad is not None})""")
    src=once(src,'            opt.step()',"""            opt.step()
            probe('updated',{pfx+k:p for pfx,m in [('head.',head),('encoder.',pipe.model)] for k,p in m.named_parameters()})""")
    src=once(src,'    sch.step()',"""    sch.step()
    if ep==68:
        log('No nonfinite value reproduced through epoch 69');sys.exit(0)""")
    src=once(src,'RES = "/root/autodl-tmp/code/runs/full_validation"','RES = args.out_dir')
    rp=(S/'t19_runner.py').read_text()
    rp=rp[:rp.index('opt = torch.optim.AdamW')]+"""
import random
base='/root/autodl-tmp/code/runs/ablation_main_20261217/T19_multiseed'
pre=base+'/checkpoints/'+TAG
with torch.serialization.safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),np.core.multiarray.scalar]):
    ck=torch.load(pre+'.head.pt',map_location='cpu',weights_only=True)
pipe.model.load_state_dict(torch.load(pre+'.encoder.pt',map_location='cpu',weights_only=True))
head.load_state_dict(ck['head'])
pipe.model.eval();head.eval()
rng=ck['eval_rng']
random.setstate((3,tuple(rng['python']),rng['python_gauss']))
np.random.set_state(('MT19937',np.array(rng['numpy_key'],dtype='uint32'),rng['numpy_pos'],rng['numpy_has_gauss'],rng['numpy_cached_gauss']))
torch.set_rng_state(torch.tensor(rng['torch'],dtype=torch.uint8))
torch.cuda.set_rng_state(torch.tensor(rng['cuda'],dtype=torch.uint8))
"""+rp[rp.index('def score(T_list):'):rp.index('EV = p1a_eval.full_eval')]+"""
orig=np.load(base+'/raw_scores/'+TAG+'.npz')
new=dict(scores=test_s,val_scores=val_scores,channel_residual=test_ch,val_channel=val_channel,units=test_u,wt=test_wt,y=test_y,yl=test_yl,test_top3=test_top3,val_top3=val_top3,test_all=test_all,val_all=val_all)
assert set(orig.files)==set(new)
results={k:dict(exact=(orig[k].shape==v.shape and orig[k].dtype==v.dtype and orig[k].tobytes()==v.tobytes()),max_delta=float(np.max(np.abs(orig[k].astype(float)-v.astype(float))))) for k,v in new.items()}
json.dump(results,open(OD+'/replay.json','w'),indent=2)
print(results)
sys.exit(0 if all(x['exact'] for x in results.values()) else 4)
"""
    for name,x in [('trace42',src),('replay123',rp)]:
        compile(x,name,'exec')
        (Q/(name+'.py')).write_text(x)
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        build()
        for sub in ['trace42','replay123']:(Q/sub).mkdir(exist_ok=True)
        a=json.loads((T/'CODEX_RELEASED').read_text())
        a.update(variants=['HPTLPT'],arms=['full'],seeds=[123],scope='evaluation-only replay',n_positions=1)
        (Q/'replay123'/'CODEX_RELEASED').write_text(json.dumps(a))
        sys.exit()
    name=sys.argv[1]
    g={'trace42':1,'replay123':0}[name]
    lock=(Q/(name+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record(name,'idle_only_planned')
    while True:
        active=False
        for i in range(4):
            with (Q/f'worker{i}.lock').open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: active=True
        if not active and not list(proc()): break
        time.sleep(30)
    idle(g)
    if name=='trace42':
        args='--exp finetune --ep 300 --dataset DS08c --noncross-flight --strict-stats --p1a --seed 42 --tag diagnostic_DS08c_no42 --save-ckpt full --official-split --no-film'.split()
    else: args='--variant HPTLPT --arm full --seed 123 --unit-holdout --noncross-flight'.split()
    env=dict(os.environ,PYTHONPATH=str(S)+':/root/autodl-tmp/code/src',CUDA_VISIBLE_DEVICES=str(g))
    with (Q/name/'run.log').open('x') as out:
        record(name,'diagnostic_started',gpu=g)
        rc=sp.call([PY,str(Q/(name+'.py')),*args,'--gpu',str(g),'--out-dir',str(Q/name)],env=env,cwd=S,stdout=out,stderr=sp.STDOUT)
    record(name,'diagnostic_exit',rc=rc)

