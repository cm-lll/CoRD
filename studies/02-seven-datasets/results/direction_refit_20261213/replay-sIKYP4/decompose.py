"""After scoring only. Decompose unguarded estimates on the sampled shapes."""
import json
from functools import lru_cache
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from scipy.special import logsumexp,softmax,rel_entr
from pathlib import Path
import sys
import pandas as pd,numpy as np
if __package__:from . import cases,verify
else:import cases,verify
D=cases.D;p=cases.p;e=verify.estimator;m=verify.model
@lru_cache(16000)
def atom_mass(atoms,pi):
    ev,w,xx,wx,yy,wy=m.integral_inputs(atoms,8)
    entropy=-pi*np.log(pi)-(1-pi)*np.log1p(-pi)
    ans=np.zeros(ev.shape+(len(atoms),))
    for a,x in enumerate(xx):
        for b,v in enumerate(yy):
            r=x[:,:,:,None,None]
            q=r+(v[:,:,None,:,None]-r)*m.LAM[1:]
            z=pi*r+(1.-pi)*q
            gap=(pi*r*np.log(r)+(1.-pi)*q*np.log(q)-z*np.log(z))/entropy
            ans[a,b,1:]=np.einsum('zkijl,zki,zkj,zl->lk',gap,wx[a],wy[b],w[a,b,:,1:],optimize=True)
    return logsumexp(ev,axis=0),np.sum(ans*softmax(ev,axis=0)[...,None],axis=0)

def analyze(obs,sample):
    pair,f=sample; idx=np.repeat(f['group'],8);H=f['H']
    details=[]
    for g in np.unique(idx):
        shape,r,s,keys,px,py=obs[g]
        P=dict(zip(map(e.parse,keys),np.diff(np.r_[0.,px])))
        Q=dict(zip(map(e.parse,keys),np.diff(np.r_[0.,py])))
        select=idx==g;n=int(select.sum());pi=r/(r+s)
        x,y=[Counter(map(e.parse,row[select])) for row in np.asarray(pair)]
        U=p.u_law(shape)
        atoms=sorted(U,key=lambda k:(U[k],x[k],y[k],k))
        inp=tuple((U[k],x[k],y[k]) for k in atoms)
        logev,conditional=atom_mass(inp,pi)
        cols=[]
        poly=e.moments(n,pi)[0]
        for k in atoms:
            a=P.get(k,0.);b=Q.get(k,0.);z=pi*a+(1-pi)*b
            entropy=-pi*np.log(pi)-(1.-pi)*np.log1p(-pi)
            gt=(pi*rel_entr(a,z)+(1-pi)*rel_entr(b,z))/entropy
            t=n*(a+b)
            band=0 if t<1 else (1 if t<4 else 2)
            proj=verify.projected.table(n,pi,U[k])[0][x[k],y[k]]
            cols.append((band,gt,poly[x[k],y[k]],proj))
        details.append((H*n/48,logev,conditional,cols))
    den=[]
    for _,u,_,_ in details:
        norm=np.exp(u-u.max())
        den.append(.5*(norm+norm.mean()))
    global_posterior=softmax(np.log(den).sum(axis=0))
    out=np.zeros((3,5))
    for d,(h,u,conditional,cols) in enumerate(details):
        prior=np.exp(u-u.max())
        independent=np.einsum('ij,ijk->k',prior/prior.sum(),conditional)
        weighted=prior[:,:,None]*conditional
        post=.5*(weighted+weighted.mean((0,1)))/den[d][:,:,None]
        local=np.einsum('ij,ijk->k',global_posterior,post)
        for i,(band,gt,poly,proj) in enumerate(cols):
            out[band]+=h*np.array([gt,local[i],independent[i],poly,proj])
    return out

def one(b):
    out=[]
    for tag,row,stuff in cases.designs(b):
        if not stuff:continue
        obs=stuff[1]
        for r in range(9):
            pairs=cases.draw(tag,stuff,r)
            if not pairs:continue
            a=analyze(obs,pairs)
            for j,band in enumerate(('lt1','one_to_four','ge4')):
                out.append(dict(tag=tag,bank=b,cohort=row['cohort'],mode=row['mode'],fold=row['fold'],trial=r,band=band,
                           **dict(zip(['target','new_raw','independent_raw','poly_raw','proj_raw'],a[j]))))
    return out
def run(dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(7) as worker:
        a=pd.DataFrame([x for seq in worker.map(one,cases.BANKS) for x in seq])
    cols=['new_raw','independent_raw','poly_raw','proj_raw']
    orig=pd.concat([pd.read_csv(D/(k+'.csv.gz')) for k in ('first','repeat')]).set_index(['tag','trial'])
    actual=a.groupby(['tag','trial'])[cols].sum()
    assert len(actual)==len(orig)
    np.testing.assert_allclose(actual,orig.loc[actual.index,cols],atol=1e-9,rtol=1e-9)
    a.to_csv(dest/'attribution.csv.gz',index=False,compression=dict(method='gzip',mtime=1))
    h=a.groupby(['cohort','mode','band','bank','fold'])[['target']+cols].mean().groupby(level=[0,1,2,3]).mean()
    h.to_csv(dest/'attribution_bank.csv')
    h.groupby(level=[0,1,2]).mean().to_csv(dest/'attribution_mean.csv')
    print('reconciled',len(actual),'batch estimates')
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else D/'tables')
