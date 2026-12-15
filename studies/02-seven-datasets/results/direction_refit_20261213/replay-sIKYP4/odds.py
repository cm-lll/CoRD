"""Conditional likelihood of both signs of an unknown relation contrast."""
import numpy as np
from functools import lru_cache
from math import comb,log
from scipy.special import expit,logsumexp,softmax,entr,rel_entr
if __package__:from . import contrast
else:import contrast
B=np.array([0.,.25,.5,.75,1.,1.5,2.,2.5,3.,4.,5.,6.,8.,10.,14.,20.,32.])
@lru_cache(60000)
def moments(freq,n):
    # Conditional split has mass proportional to exp(b*(2*wx-total)/2).
    a=contrast.split(freq,n)
    d=np.array([r for r,_ in a])
    l=np.array([log(c) for _,c in a])
    ln=logsumexp(l[:,None]+.5*d[:,None]*B,axis=0)-log(comb(2*n,n))
    # Project the observed pooled mass onto two probability vectors.
    f=np.asarray(freq)/(2*n)
    f0=np.flatnonzero(f)
    u=f[f0]
    a=B[:,None]*f0[None,:]
    lo,hi=-a.max(1),-a.min(1)
    for _ in range(48):
        mid=(lo+hi)*.5
        update=(expit(mid[:,None]+a)@u)<.5
        lo=np.where(update,mid,lo)
        hi=np.where(update,hi,mid)
    p=2*expit(a+((lo+hi)*.5)[:,None])*u
    q=2*expit(-a-((lo+hi)*.5)[:,None])*u
    assert np.abs(p.sum(1)-1).max()<1e-9
    return ln,p,q
def gap(p,q,pi):
    m=pi*p+(1-pi)*q
    return (pi*rel_entr(p,m)+(1-pi)*rel_entr(q,m)).sum(1)/(entr(pi)+entr(1-pi))
def kernel(groups):
    ev=[];mom=[];mass=[]
    for n,pi,u,x,y,w in groups:
        s=w
        freq=tuple(np.bincount(s,weights=x+y).astype(int))
        ln,p,q=moments(freq,n)
        d=((x-y)@s)/2
        ev.append(np.stack([B*d-ln,-B*d-ln]))
        mom.append(np.stack([gap(p,q,pi),gap(q,p,pi)]))
        mass.append(n/48.)
    return np.stack(ev),np.stack(mom),np.asarray(mass)

def aggregate(kernel,rate=0.,spike=0.,share=1.,sign=.5):
    el,c,w=kernel
    # Independent signs per group. Shared and private absolute log-odds.
    with np.errstate(divide='ignore'):
        z=el+np.log([sign,1-sign])[None,:,None]
    L=logsumexp(z,axis=1)
    m=(np.exp(z-L[:,None,:])*c).sum(axis=1)
    prior=softmax(-rate*np.log1p(B))
    prior[0]=spike
    prior/=prior.sum()
    a=np.exp(L-L.max(axis=1,keepdims=True))
    like=share*a+(1.-share)*(a@prior)[:,None]
    mean=(share*a*m+(1.-share)*((a*m)@prior)[:,None])/like
    with np.errstate(divide="ignore"):
        logp=np.log(prior)+np.log(like).sum(axis=0)
    post=softmax(logp)
    value=w@mean@post
    return float(value),float(np.sum(L.max(1))),float(post[0])
