"""Identical readout at every scale. No access to generating mode/truth during inference."""
import numpy as np, pandas as pd, gzip, json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
if __package__:
    from research_branches.half_preference_20261213 import model as adjust
    from research_branches.preference_validation_20261213 import pilot, preference
    from research_branches.shape_allocation_20261213 import estimator,panel
    from . import forms
    D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
else:
    import adjust,pilot,preference,estimator,panel,forms
    D=Path(__file__).resolve().parent

def setup():
    forms.install(panel,pilot,estimator)
    preference.mesh=lru_cache(5)(preference.mesh.__wrapped__)

def predict(pair,f):
    rr=[r for _,_,r in adjust.observed(pair,f)]
    prob,boundary,soft,vals=adjust.core(rr)
    w=[r['mass'] for r in rr]
    scores={k:float(np.dot(w,vals[k])) for k in ('hybrid','old','half','empirical')}
    g=estimator.read(pair,f,True,True)['poly_p']
    lim=.05 if g>.001 else 1.
    size=[int(np.sqrt(2*len(z.split(',')))) for z in pair[0][::8]]
    return dict(sha=panel.digest(pair),guard=g,hybrid=min(scores['hybrid'],lim),old=min(scores['old'],lim),
           half=scores['half'],half_cap=min(scores['half'],lim),direct=scores['empirical'],
           raw_hybrid=scores['hybrid'],mix=prob,n4=size.count(4),n5=size.count(5),n6=size.count(6))
def worker(src):
    start=time.time()
    records=json.loads(gzip.decompress(src.read_bytes()))
    data=[dict(tag=tag,k=k,trial=t,**predict(pair,fr)) for tag,k,t,pair,fr in records]
    print(src.name,len(data),round(time.time()-start,2),flush=True)
    return data
def result(rows):
    pred=pd.DataFrame(rows)
    meta=pd.read_csv(D/'targets.csv',float_precision='round_trip')
    assert len(meta)==596*5 and (meta[meta.k==3].groups==0).all()
    assert (pred[['n4','n5','n6']].sum(axis=1)==6).all()
    f=meta.query('k!=3').merge(pd.DataFrame({'trial':range(9)}),how='cross')
    t=f.merge(pred,on=['tag','k','trial'],how='left',validate='1:1')
    assert np.array_equal(t['sha'].isna(),t.groups==0)
    mask=t.groups==0
    assert (t.C[mask]<1e-10).all()
    methods=['hybrid','old','half','half_cap','direct','raw_hybrid']
    t.loc[mask,methods+['n4','n5','n6']]=0.
    assert np.isfinite(t[methods]).all().all() and (t[methods].to_numpy()>=-1e-10).all()
    assert (t[methods].to_numpy()<=t.H.to_numpy()[:,None]+1e-9).all()
    return t.sort_values(['k','tag','trial'])
def check(t):
    prior=D.parent/'half_preference_20261213'/'test/scores.csv.gz'
    if not prior.exists() or not __package__:prior=D/'benchmark5.csv.gz'
    old=pd.read_csv(prior,float_precision='round_trip')
    a=t[t.k==5].sort_values(['tag','trial']).reset_index(drop=True)
    old=old.sort_values(['tag','trial']).reset_index(drop=True)
    assert len(a)==len(old)==5364
    for k in ('tag','trial','sha'):
        if not (a[k]==old[k]).all():
            print(a.loc[a[k]!=old[k],['tag','trial','sha']].head(5))
            raise ValueError(k)
    fields=['C','J','H','guard','hybrid','old','half','direct','half_cap']
    delta=(a[fields]-old[fields]).abs().max()
    print('5-node reproduction',delta)
    assert delta.max()<=2e-10
    if __package__:old[['tag','trial','sha','pgd','counts']+fields].to_csv(D/'benchmark5.csv.gz',index=False)
    else:
        x=pd.read_csv(D/'scores.csv.gz',float_precision='round_trip')
        for name in ('k','tag','trial'):assert (t[name].values==x[name].values).all()
        np.testing.assert_allclose(t[fields],x[fields],rtol=0,atol=2e-10,equal_nan=True)
        print('All scales matched')
def main(workers):
    paths=sorted((D/'draws').glob('*.json.gz'),key=lambda a:-a.stat().st_size)
    assert len(paths)==88
    rows=[]
    with ProcessPoolExecutor(workers,initializer=setup) as pool:
        for task in as_completed([pool.submit(worker,q) for q in paths]):rows.extend(task.result())
    t=result(rows)
    if __package__:t.to_csv(D/'scores.csv.gz',index=False)
    check(t)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else (18 if __package__ else 4))
