"""Refit prior from archived OLD conditional counts. Excludes truth, graph IDs,
true outcome probabilities and scores. Modes are used only for reweighting."""
import json,sys
from pathlib import Path
import pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
if __package__:
    from . import preference as m
    D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
else:
    import preference as m
    D=Path(__file__).resolve().parent
def write():
    from . import dev
    a,y=dev.data()
    a[['index','group','n','pi','u','x','y']].to_csv(D/'prior_counts.csv.gz',index=False,compression=dict(method='gzip',mtime=1))
    y[['bank','mode']].to_csv(D/'prior_tasks.csv.gz',index=False,compression=dict(method='gzip',mtime=1))
def basis():
    return m.mass([2,1,1],[1,2,1,1],[1,2,1,1,1,1]).ravel()
def fit(L,t,z,names):
    """Fit by weighted probability of the observed counts, 90 EM updates."""
    w=(1./t.groupby('mode').bank.transform('size')).to_numpy()
    w*=len(t)/9./w.sum()
    P=np.full((z.shape[1],72),1./72)
    for _ in range(90):
        v=(L*(z@P)).sum(1)
        p=P*((z*(w/v)[:,None]).T@L)+.1
        P=p/p.sum(1,keepdims=True)
    return P.tolist()
def block(a):
    rows=[]
    for (i,_),r in a.groupby(['index','group']):
        atoms=tuple(sorted(zip(r.u,r.x,r.y)))
        z=m.grid(atoms,float(r.pi.iloc[0]))[0].ravel()
        rows.append((i,z))
    return rows
def replay():
    a=pd.read_csv(D/'prior_counts.csv.gz',float_precision='round_trip')
    t=pd.read_csv(D/'prior_tasks.csv.gz')
    assert list(a)==['index','group','n','pi','u','x','y'] and list(t)==['bank','mode']
    assert len(t)==11628 and (a.groupby('index')[['x','y']].sum()==48).all().all()
    g=a.groupby(['index','group']).first()
    z=np.sqrt((g.n*(2*g.pi-1)**2/48).groupby(level=0).sum().to_numpy())
    with ProcessPoolExecutor(7) as pool:
        h=list(pool.map(block,[a[a['index']%7==i] for i in range(7)]))
    log=np.zeros((len(t),72));p=basis()
    for r in h:
        for i,l in r:log[i]+=np.log(.75*l+.25*(l@p))
    L=np.exp(log-log.max(1,keepdims=True))
    out={}
    v=np.c_[1-z,z]
    out['unconditional']=fit(L,t,np.ones((len(t),1)),None)
    out['all']=fit(L,t,v,None)
    for name in sorted(set(t.bank)):
        keep=t.bank!=name
        out[name]=fit(L[keep],t[keep],v[keep],name)
    if __package__:
        ref=json.loads((D/'cond0.75.json').read_text())
        for k in out:
            if k=='unconditional':continue
            r=ref['linear_mode_all_ALL' if k=='all' else 'linear_mode_cross_'+k]
            np.testing.assert_allclose(out[k],r,rtol=1e-8,atol=1.e-9)
    if '--write' in sys.argv:(D/'params.json').write_text(json.dumps(out))
    stored=json.loads((D/'params.json').read_text())
    for k in out:np.testing.assert_allclose(out[k],stored[k],rtol=1e-8,atol=1.e-9)
    print('Prior and seven historical exclusions reproduced from earlier counts',flush=True)
if __name__=='__main__':
    if '--write' in sys.argv:write()
    replay()
