"""Frozen comparisons. Blind estimation is separated from truth joins."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,time,sys
from collections import Counter
from scipy.special import logit
from concurrent.futures import ProcessPoolExecutor,as_completed
if __package__:
    from . import panel as lib
    from .estimator import compare
    from research_branches.js_transfer_20261212 import score as ro
    from research_branches.graph_holdout_20261213.score import form
else:
    import panel as lib
    from estimator import compare
    import readouts as ro
    from score import form
D=lib.D
A=D/'sample'
load=lib.load
def primary(b):
    f=A/b
    cases=load(f/'cases.json')
    base=load(f/'inputs.json')
    frames=load(f/'frame.json')
    out=[]
    for t,v in cases.items():
        y=compare(v)
        if v:
            assert v['adaptive']==[base[t],frames[t]]
        out.append(dict(tag=t,draw_sha=lib.digest(base.get(t)),**y))
    return pd.DataFrame(out)
def other(b):
    f=A/b
    if __package__:
        fit=load(f/'fit.json')['cp']
        cv=load(f/'cp/pgd/cv.json')
        proba={k:load(f/'individual'/(k+'.json')) for k in load(f/'inputs.json')}
        logs=[l for j in range(4) for l in (f/f'pgd-{j}.log').read_text().splitlines()]
        assert sorted(l for l in logs if l in proba)==sorted(proba)
        drift=[float(l.split()[-1]) for l in logs if l.startswith('max drift')]
        assert len(drift)==4 and max(drift)<1e-4
        print('PGD',b,cv['chosen'],len(proba),max(drift),flush=True)
        for n,x in [('probabilities',proba),('history',fit),('cv',cv)]:
            (f/(n+'.json')).write_text(json.dumps(x))
    else:fit,cv,proba=[load(f/(n+'.json')) for n in ('history','cv','probabilities')]
    assert lib.digest(fit)==cv['history_sha'] and len(cv['cv'])==6
    H=ro.History([np.array(v) for v in fit])
    def group(k):return form(tuple(map(int,k.split(','))))
    ph,qh=[Counter(map(group,r)) for r in np.concatenate(fit,axis=1)]
    frames=load(f/'frame.json')
    out=[]
    for t,pair in load(f/'inputs.json').items():
        fr=frames[t];n=48//len(fr['pi'])
        code=list(map(group,np.ravel(pair)))
        assert n==8 and all(len(set(code[i:i+n]+code[48+i:48+i+n]))==1 for i in range(0,48,n))
        q=np.asarray(proba[t]);assert q.shape==(2,48)
        h=lib.digest(pair)
        z=ro.compute(H,pair,dict(probabilities=q,draw_sha=h,**ro.contrast(2*q-1)))
        grouped={z:i for i,z in enumerate(sorted(set(code)))}
        w=ro.pgd_log_parts((1-q).ravel(),ro.Y,np.array([grouped[k] for k in code]))[0]
        assert abs(w.within-z['pgd_W'])<1.e-10
        pi=np.repeat(fr['pi'],n)
        offset=np.log([(qh[a]+.5)/(ph[a]+.5) for a in code[:48]])
        l=logit(np.clip(1-q,1.e-8,1-1.e-8))-offset
        norm=np.logaddexp(np.log(pi),np.log1p(-pi)+l)
        e=-pi*np.log(pi)-(1-pi)*np.log1p(-pi)
        rebase=np.mean((-pi*norm[0]+(1-pi)*(l[1]-norm[1]))/e)
        out.append(dict(tag=t,draw_sha=h,pgd=fr['H']*w.within,rebase=fr['H']*np.clip(rebase,0.,1.),
                           counts=fr['H']*z['counts_W'],direct=fr['H']*z['direct_W']))
    return pd.DataFrame(out)
def repeats(b):
    ref=load(A/b/'cases.json')
    out=[]
    for b,mo,j,i,p,q,mx in lib.tasks(b,False):
        t=f'{b}-{mo}-{j}-{i}'
        if not p or not q:continue
        arr,_,_=lib.rows(p,q,mo)
        a=lib.Allocation([r[:3] for r in arr])
        for r in range(17):
            if arr:
                sel,u=a.designs(t,r)
                d={name:lib.access(a,arr,ids,u) for name,ids in sel}
            else:d={}
            if r==0:
                assert lib.digest(d)==lib.digest(ref[t])
                continue
            result=compare(d,False)
            out.append(dict(tag=t,trial=r,draw_sha=lib.digest(d),**{k:v for k,v in result.items() if not k.endswith('_p')}))
    return pd.DataFrame(out)
def run(func,ready,folder):
    folder.mkdir(parents=True,exist_ok=True)
    todo=lib.BANKS.copy()
    jobs={}
    with ProcessPoolExecutor(7) as w:
        for _ in range(1800):
            for b in todo.copy():
                if (A/b/ready).exists():
                    jobs[w.submit(func,b)]=b;todo.remove(b)
            for job in list(jobs):
                if job.done():
                    b=jobs.pop(job);v=job.result()
                    v.to_csv(folder/(b+'.csv'),index=False)
                    print('scored',func.__name__,b,len(v),flush=True)
            if not todo and not jobs:break
            time.sleep(2)
    assert not todo and not jobs
    dest=folder/'all.csv.gz'
    pd.concat([pd.read_csv(folder/(b+'.csv')) for b in lib.BANKS]).to_csv(dest,index=False,compression=dict(method='gzip',mtime=1))
    (folder/'all.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
if __name__=='__main__':
    action=sys.argv[1]
    run(dict(primary=primary,other=other,repeats=repeats)[action],'pgd.ready' if action=='other' else 'complete',D/action)
