"""Condition on total cross-relation wedges and integrate over the nuisance cell counts."""
from functools import lru_cache
from itertools import combinations,groupby
from math import isqrt,comb,log,lgamma
import numpy as np
from scipy.special import logsumexp,rel_entr
if __package__:
    from research_branches.preference_validation_20261213 import pilot
else:import pilot
@lru_cache(80000)
def wedge(k):
    n=isqrt(len(k)*2);d=[0]*n
    for (i,j),v in zip(combinations(range(n),2),k[n:]):
        if v:d[i]+=1;d[j]+=1
    # The within-relation part is constant throughout a shape.
    return sum(v*(v-1)//2 for v in d)
def cells(pair,f):
    for _,parts in groupby(pilot.cells(pair,f),lambda a:a[0]):
        c=list(parts);n,pi=c[0][2:4]
        u,x,y=np.array([row[4:] for row in c]).T
        w=np.array([wedge(row[1]) for row in c])
        yield n,pi,u,x.astype(int),y.astype(int),w-w.min()

# Null label split conditional on the observed pooled counts. Exact integer upper tail.
@lru_cache(50000)
def ways(freq,n):
    m=2*n
    pol={0:1}
    for w,c in enumerate(freq):
        m-=c
        if not c:continue
        nxt={}
        for s,count in pol.items():
            for j in range(max(0,n-s-m),min(c,n-s)+1):
                nxt[s+j]=nxt.get(s+j,0)+((count*comb(c,j))<<(96*j*w))
        pol=nxt
    return pol[n]
def test(groups):
    hist=total=1
    threshold=0
    for n,pi,u,x,y,w in groups:
        freq=np.bincount(w,weights=x+y).astype(int).tolist()
        hist*=ways(tuple(freq),n)
        total*=comb(2*n,n)
        threshold+=int(w@x)
    mask=(1<<96)-1
    assert total<mask and hist%mask==total
    return ((hist>>(96*threshold))%mask)/total
@lru_cache(50000)
def power(pol,n):
    if n==0:return np.ones(1)
    if n==1:return np.array(pol)
    a=power(pol,n//2)
    b=np.convolve(a,a)
    return np.convolve(b,pol) if n%2 else b
@lru_cache(10000)
def mult(n):return np.array([comb(n,i) for i in range(n+1)])
def cond(u,w,n,outside,total,normalizer):
    # E[1{N_j=i}|sum W=total] using the coefficient of z^(total-i*w_j).
    out=np.zeros((len(u),n+1))
    for j,(p,s) in enumerate(zip(u,w)):
        others=u.copy();others[j]=0.
        rest=np.bincount(w,weights=others)
        a=outside
        for i in range(n,-1,-1):
            loc=total-i*s
            if 0<=loc<len(a):out[j,i]=a[loc]
            a=np.convolve(rest,a)
        out[j]*=mult(n)*p**np.arange(n+1)/normalizer
    assert abs(out.sum(1)-1.).max()<1.e-8
    return out
@lru_cache(8000)
def loss(n,k,pi,alpha):
    p=(np.arange(n+1)+alpha)/(n+k*alpha)
    z=pi*p[:,None]+(1.-pi)*p[None,:]
    return (pi*rel_entr(p[:,None],z)+(1-pi)*rel_entr(p[None,:],z))/(-pi*np.log(pi)-(1-pi)*np.log1p(-pi))
def estimate(groups,alphas=(.5,)):
    polys=[power(tuple(np.bincount(w,weights=u)),n) for n,_,u,x,y,w in groups]
    tx,ty=[sum(int(r[i]@r[-1]) for r in groups) for i in [3,4]]
    full=np.ones(1)
    for q in polys:full=np.convolve(full,q)
    den=full[[tx,ty]]
    assert np.all(den>0)
    score=np.zeros((4,len(alphas)))
    for idx,(n,pi,u,x,y,w) in enumerate(groups):
        rest=np.ones(1)
        for i,pol in enumerate(polys):
            if i!=idx:rest=np.convolve(rest,pol)
        a=cond(u,w,n,rest,tx,den[0])
        b=cond(u,w,n,rest,ty,den[1])
        c=mult(n)[None,:]*u[:,None]**np.arange(n+1)*(1-u[:,None])**np.arange(n,-1,-1)
        obsx=np.eye(n+1)[x]
        coeff=np.stack([a.T@b,a.T@c,obsx.T@b,obsx.T@c])
        for j,alpha in enumerate(alphas):
            score[:,j]+=n/48.*(loss(n,len(u),pi,alpha)*coeff).sum(axis=(1,2))
    return score
