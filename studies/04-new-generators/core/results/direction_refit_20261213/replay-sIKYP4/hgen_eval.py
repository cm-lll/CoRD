"""Additional out-of-training HGEN check. Use the same fixed conditional access and baselines."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,time,sys
import numpy as np,pandas as pd
if __package__:from . import verify,cases
else:import verify,cases
p=cases.p
D=cases.D/'hgen'
BANKS=('IMDB','PubMed')
def collect(b):
    from research_branches.graph_holdout_20261213 import collect as c
    root=D/'sample'/b
    root.mkdir(exist_ok=True,parents=True)
    for name in ('cp','fit.json','queries.json'):
        if not (root/name).exists():(root/name).symlink_to(p.OLD/b/name)
    ref=D/'data'/b/'reference.npz'
    with np.load(ref) as z:g=z['types'],z['schema'],z['edges'],z['relations']-1
    orig=c.census(g)
    assert orig==p.load(p.OLD/b/'laws'/'ref_0.json')['counts']
    c.save(root/'ref.json',dict(counts=orig))
    records=[];successful=[]
    for row in p.load(D/'split.json'):
        if row['dataset']!=b:continue
        seed=row['train']
        run=D.parents[1]/'hgen_new_blocks_20261211'/'run'/(b+'_s'+str(seed))
        rec=p.load(run/'summary.json')
        assert rec['train_seed']==seed and rec['D_updates']==3750 and rec['G_updates']==750
        assert [r['sample_seed'] for r in rec['requests']]==[2026102821,2026102822]
        for s in rec['requests']:
            j=s['sample_seed']
            path=run/('sample_'+str(j))/'graph.npz'
            assert c.sha(path)==s['graph_sha256'] and c.sha(ref)==s['reference_sha256'] and c.sha(run/'final.pt')==s['weight_sha256']
            tag=f'{b}-hgen-{seed}-{j}'
            records.append(dict(tag=tag,bank=b,train=seed,assembly=j,complete=s['complete'],simple=s['simple'],weight=s['weight_sha256'],graph=s['graph_sha256'],included=False))
            if not s['simple'] or not s['complete']:continue
            with np.load(path) as z:q=z['types'],z['schema'],z['edges'].T,z['relations']-1
            for a,v in zip(g[:2],q[:2]):np.testing.assert_array_equal(a,v)
            counts=c.census(q)
            truth=c.paircheck(g,q,orig,counts)
            if not truth['defined']:continue
            records[-1]['included']=True
            c.save(root/(tag+'.json'),dict(counts=counts,**truth))
    c.save(root/'requests.json',records)
    inputs,frames,_=generate(b,False)
    c.save(root/'inputs.json',inputs);c.save(root/'frame.json',frames)
    (root/'complete').write_text(str(len(inputs)))
    print('HGEN available',b,len(inputs),len(records),flush=True)
def generate(b,calculate):
    rec=D/'sample'/b
    P=p.hist(rec/'ref.json')
    inputs={};frames={};rows=[]
    for item in p.load(rec/'requests.json'):
        if not item['included']:continue
        tag=item['tag']
        loc=rec/(tag+'.json');Q=p.hist(loc)
        obs,C,B=p.rows(P,Q,'hgen')
        assert abs(p.load(loc)['C']-C)<1.e-10
        alloc=p.Allocation([t[:3] for t in obs])
        assert alloc.H>0
        for trial in (range(9) if calculate else [0]):
            z=cases.draw(tag,(alloc,obs),trial)
            if not trial:inputs[tag],frames[tag]=z
            if calculate:
                rows.append(dict(tag=tag,draw_sha=p.digest(z[0]),bank=b,train=item['train'],assembly=item['assembly'],
                       trial=trial,C=C,J=C+B,H=alloc.H,**verify.compute(z,trial==0,b)))
    return inputs,frames,rows
def results(out):
    out.mkdir(exist_ok=True,parents=True)
    summaries=[];batches=[];by_fit=[]
    for b in BANKS:
        inputs,frames,rows=generate(b,True)
        assert inputs==p.load(D/'sample'/b/'inputs.json') and frames==p.load(D/'sample'/b/'frame.json')
        verify.measure.A=D/'sample'
        other=verify.measure.other(b)
        t=pd.DataFrame(rows)
        f=t[t.trial==0].merge(other,on=['tag','draw_sha'],validate='one_to_one')
        assert len(f)==len(inputs)
        batches.extend((f,t[t.trial>0]))
        for mode,u,names in [('fixed',f,verify.FAST+verify.REF),('redraw',t[t.trial>0],verify.FAST)]:
            for k in names+['new_raw']:
                per=u[['train','C',k]].assign(err=abs(u.C-u[k])).groupby('train').mean()
                for seed,r in per.iterrows():
                    by_fit.append(dict(panel=mode,bank=b,seed=seed,method=k,C=r.C,estimate=r[k],mae=r.err))
                summaries.append(dict(panel=mode,bank=b,method=k,n=len(per),C=per.C.mean(),estimate=per[k].mean(),mae=per.err.mean()))
    pd.concat(batches,ignore_index=True).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(by_fit).to_csv(out/'training.csv',index=False)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'summary.csv',index=False)
    print(summary.round(6).to_string(index=False))
if __name__=='__main__':
    if sys.argv[1]=='collect':
        with ProcessPoolExecutor(2) as w:list(w.map(collect,BANKS))
    else:results(D/'tables')
