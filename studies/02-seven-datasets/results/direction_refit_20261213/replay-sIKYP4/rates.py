"""Conditional paired rate mixtures. Only historical COUNTS and categories used.
Query-time inputs are two lists of outcomes, group weights and shape odds."""
import itertools, math
from pathlib import Path
from functools import lru_cache
import pandas as pd,numpy as np
from scipy.special import softmax,xlogy
if __package__:from . import cases, pilot,proposal
else:import cases,pilot,proposal
D=cases.D
def export():
    parts=[]
    for k,p in enumerate(['head_tail_20261213','shared_preference_20261213']):
        root=D.parent/p
        a=pd.read_csv(root/'pilot_counts.csv.gz',usecols=['index','tag','trial','group','n','u','x','y'])
        y=pd.read_csv(root/'pilot_batches.csv.gz',usecols=['bank','mode'])
        a['atom']=a.groupby(['index','group']).cumcount()
        z=a.join(y,on='index')
        z['panel']=k
        parts.append(z)
    out=pd.concat(parts).groupby(['bank','mode','panel','tag','group','atom']).agg(
        u=('u','first'),ud=('u','nunique'),x=('x','sum'),y=('y','sum'),n=('n','sum')).reset_index()
    assert out.ud.max()==1
    out.drop(columns='ud').to_csv(D/'old_counts.csv.gz',index=False,compression={'method':'gzip','mtime':1})
def signature(u):return tuple(np.asarray(u).round(9))
@lru_cache(None)
def orders(u):
    return np.array([idx for idx in itertools.permutations(range(len(u))) if tuple(u[i] for i in idx)==u])
@lru_cache(maxsize=1)
def library(ignore):
    a=pd.read_csv(D/'old_counts.csv.gz')
    if ignore:a=a[a.bank!=ignore]
    classes={'self':0,'shapes':0,'cp':1,'hgen':1,'perm':2,'weak':3,'tilt':4}
    group=a.groupby(['panel','tag','group'],sort=False).ngroup()
    a=a.assign(c=classes_array(a['mode'],classes),i=group).sort_values(['i','u','x','y'])
    cuts=np.flatnonzero(np.diff(a.i))+1
    db={}
    for part in np.split(a[['c','u','x','y']].to_numpy(),cuts):
        key=signature(part[:,1])
        db.setdefault(key,[]).append((int(part[0,0]),part[:,2:].T.ravel()))
    return db
def classes_array(x,d):return x.map(d).astype(int)
def templates(u,arr):
    # Use both boundary and interior rates. The support does not contain graph identifiers.
    k=len(u)
    if k==2:
        g=.5-.5*np.cos(np.arange(25)*np.pi/24)
        x,y=np.meshgrid(g,g)
        p=x.ravel();q=y.ravel()
        return np.column_stack([p,1.-p,q,1.-q])
    a=np.array(u);a=a/a.sum()
    z=np.vstack([a,.5*(a+np.eye(k)),np.eye(k)])
    candidates=[np.column_stack([np.repeat(z,len(z),axis=0),np.tile(z,(len(z),1))])]
    if len(arr):
        m=arr.reshape(-1,2,k)
        prob=m/m.sum(2,keepdims=True)
        for h in [0.,.05]:
            z=h*a+(1.-h)*prob
            candidates.append(z.reshape(-1,2*k))
            candidates.append(np.tile(z.mean(1),(1,2)))
    points=np.unique(np.round(np.vstack(candidates),9),axis=0).reshape(-1,2,k)
    return (points/points.sum(2,keepdims=True)).reshape(-1,2*k)
@lru_cache(None)
def fit(u,ignore=''):
    db=library(ignore).get(u,[])
    k=len(u)
    c=np.array([v[0] for v in db],int)
    arr=np.array([v[1] for v in db]).reshape(-1,2*k)
    base=templates(u,arr)
    # Quotient out permutations with the same alignment probability.
    perms=orders(u)
    idx=np.column_stack([perms,perms+k])
    atoms=base[:,idx].reshape(-1,2*k)
    lp=np.log(np.maximum(atoms,1.e-100))
    near=np.max(abs(base[:,:k]-base[:,k:]),axis=1)<1e-8
    # Exact common component. Remaining columns also permit common preferences.
    prior=np.ones((len(base),5))
    prior[:,0]=near
    prior/=prior.sum(0)
    if len(arr):
        x,inv=np.unique(arr,axis=0,return_inverse=True)
        h=np.zeros((len(x),5))
        np.add.at(h,(inv.reshape(-1),c),1.)
        if k==2:
            # grid already closed under exchange
            log=x@np.log(np.maximum(base,1.e-100)).T
            L=np.exp(log-log.max(1,keepdims=True))
            L=(L+L[:,::-1])*.5
        else:
            rows=[]
            for start in range(0,len(x),64):
                log=x[start:start+64]@lp.T
                rows.append(np.exp(log-log.max(1,keepdims=True)).reshape(len(log),len(base),-1).mean(2))
            L=np.concatenate(rows)
        P=prior.copy()
        for _ in range(40):
            W=P*(L.T@(h/np.maximum(L@P,1.e-290)))+prior
            P=W/W.sum(0)
        prior=P
    W=np.repeat(prior,len(idx),axis=0)/len(idx)
    assert np.max(abs(W.sum(0)-1))<1.e-8
    return lp,atoms[:,:k],atoms[:,k:],W

def details(pair,f,ignore=''):
    W=[];prob=[];e=[];second=[]
    for _,batch in itertools.groupby(pilot.cells(pair,f),key=lambda r:r[0]):
        g=sorted(batch,key=lambda r:r[4:])
        u,x,y=np.array([z[4:] for z in g]).T
        pi=g[0][3]
        lp,p,q,prior=fit(signature(u),ignore)
        l=lp@np.r_[x,y]
        l=np.exp(l)
        joint=l[:,None]*prior
        gap=proposal.gap(p,q,pi).sum(1).clip(0,1)
        prob.append(joint.sum(0))
        e.append(gap@joint)
        second.append((gap**2)@joint)
        W.append(x.sum()/48.)
    return np.array(W),np.array(prob),np.array(e),np.array(second)
def estimates(parts,f):
    w,l,g,m2=parts
    def calc(mix,pr):
        def shrink(x):return x*mix+(1.-mix)*(x@pr)[:,None]
        den=shrink(l).clip(1.e-250)
        est=shrink(g)/den
        logev=np.log(den)
        post=softmax(np.log(pr)+logev.sum(0))
        means=w@est
        spread=(w*w)@np.maximum(0.,shrink(m2)/den-est**2)
        mu=post@means
        sd=np.sqrt(max(0.,post@(means**2+spread)-mu**2))
        return mu,sd,post[0]
    a=np.ones(5)/5
    rms=np.mean((2*np.array(f['pi'])-1.)**2)**.5
    b=(1.-rms)*a+rms*np.array([.25,.5,.25,0,0])
    mu,sd,p0=calc(.90,b)
    return dict(learned=mu,indep=calc(0,b)[0],tied=calc(1.,b)[0],even=calc(.90,a)[0],sd=sd,null=p0)
def raw(pair,f,ignore=''):return estimates(details(pair,f,ignore),f)
if __name__=='__main__':export()
