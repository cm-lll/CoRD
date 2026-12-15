"""Grouped conditional estimators. Input: 48 paired keys, masses summarized in frame."""
import math
from functools import lru_cache
import numpy as np
from scipy.special import rel_entr
if __package__:
    from research_branches.graph_holdout_20261213.score import form,u_law
    from research_branches.shared_risk_20261212.polynomial import grid,coeff
else:
    from score import form,u_law
    from polynomial import grid,coeff
MASK=np.random.default_rng(12130463).integers(0,2,size=(48,2000))
MASK[:,0]=1
LN2=np.log(2.)
@lru_cache(maxsize=50000)
def parse(k):return tuple(map(int,k.split(',')))
@lru_cache(maxsize=4000)
def moments(n,pi):
    a=grid(n)
    z=np.zeros((n+1,n+1))
    h=-pi*np.log2(pi)-(1-pi)*np.log2(1-pi)
    for k in range(2,9):
        probs=[math.comb(k,j)*pi**j*(1-pi)**(k-j) for j in range(k+1)]
        gap=pi*a[:,k,None]+(1-pi)*a[None,:,k]-(a[:,:k+1]*probs)@a[:,k::-1].T
        if k==2:quad=gap/LN2
        z+=coeff(8)[k]*gap
    return z/h,quad/h
@lru_cache(maxsize=40000)
def slope(n,pi,u):
    t=np.arange(n)/(n-1)
    y=pi*t+(1-pi)*u
    gap=(pi*rel_entr(t,y)+(1-pi)*rel_entr(u,y))/(-pi*np.log(pi)-(1-pi)*np.log1p(-pi))
    return np.divide(gap,t-u,out=np.zeros_like(t),where=np.abs(t-u)>1.e-12)
def read(pair,fr,merge,complete=True):
    a=np.asarray(pair);assert a.shape==(2,48)
    width=48//len(fr['pi'])
    ids=np.repeat(fr['group'] if merge else np.arange(len(fr['group'])),width)
    pri=np.repeat(fr['pi'],width)
    chunks=[]
    for idx in np.unique(ids):
        block=np.flatnonzero(ids==idx)
        n=len(block)
        pi=pri[block[0]]
        assert (pri[block]==pi).all() and n>=8
        keys,c=np.unique(a[:,block],return_inverse=True)
        c=c.reshape(2,n)
        null=u_law(form(parse(keys[0])))
        T=np.array([slope(n,pi,null[parse(k)]) for k in keys])
        ix=(np.arange(len(keys))[:,None,None]==c).astype(float)
        both=(ix[:,0]*ix[:,1]).sum(1).astype(int)[:,None]
        totals=ix.sum((1,2)).astype(int)[:,None]
        chunks.append((block,n,T,ix,both,totals,moments(n,pi)))
    def calc(masks):
        res=np.zeros((3,masks.shape[1]))
        for block,n,T,ix,both,tot,(poly,quad) in chunks:
            mask=masks[block]
            r=(ix[:,0]@mask+ix[:,1]@(1-mask)).astype(int)
            q=tot-r
            ix0=np.arange(len(T))[:,None]
            res[0]+=((r-both)*T[ix0,np.maximum(0,r-1)]-(q-both)*T[ix0,np.minimum(n-1,r)]).sum(0)
            res[1]+=n*poly[r,q].sum(0)
            res[2]+=n*quad[r,q].sum(0)
        return res*(fr['H']/48)
    out=calc(MASK if complete else MASK[:,:1])
    if not complete and max(out[0,0],out[1,0])>.05:out=calc(MASK)
    z=dict(distinct=len(set(fr['group'])),blocks=len(chunks))
    for k,v in zip(['sec','poly','quad'],out):
        raw=v[0];value=float(np.clip(raw,0.,fr['H']))
        p=float(np.mean(v>=raw-1e-10)) if len(v)>1 else None
        if k!='quad' and value>.05 and p>.001:value=.05
        z.update({k:value,k+'_raw':raw,k+'_p':p})
    return z
def compare(d,complete=True):
    vals={}
    for key,method,merge in [('a','adaptive',True),('r','random6',True),('u','adaptive',False),('o','old3',False)]:
        if d:z=read(*d[method],merge,complete)
        else:z={m+s:0. for m in ['sec','poly','quad'] for s in ['','_raw','_p']}
        vals.update({key+'_'+k:v for k,v in z.items()})
    return vals
if __name__=='__main__':
    from research_branches.graph_holdout_20261213.score import D,load,BANKS
    from research_branches.graph_holdout_20261213.small import secants
    from research_branches.shared_risk_20261212.estimate16 import row
    n=0;err=0
    for b in BANKS:
        path=D/'small'/b
        frames=load(path/'frame.json')
        for tag,pair in list(load(path/'inputs.json').items())[::6]:
            f=frames[tag];z=read(pair,dict(f,group=[0,1,2]),False)
            s=secants(pair,f,MASK);t=row(pair,f,MASK)
            errors=[abs(z['sec_raw']-s['sec_raw']),abs(z['poly_raw']-t['poly_raw']),abs(z['quad_raw']-t['quadratic_raw']),abs(z['sec_p']-s['sec_p']),abs(z['poly_p']-t['poly_p'])]
            err=max(err,max(errors));n+=1
    print('reproduction',n,err)
    assert err<1e-9
