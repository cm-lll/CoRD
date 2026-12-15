"""Shape-conditional label tests. All directions are chosen before splitting pooled counts."""
from math import comb,log
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp
if __package__:from . import wedge
else:import wedge
MASK=(1<<96)-1

@lru_cache(20000)
def split(freq,n):
    pol=wedge.ways(freq,n)
    w=sum(j*v for j,v in enumerate(freq))
    atoms=[]
    i=0
    while pol:
        c=pol&MASK
        if c:atoms.append((2*i-w,c))
        i+=1;pol>>=96
    assert sum(c for _,c in atoms)==comb(2*n,n)
    return atoms

def rank(d):
    # integer approximation to log cosh of half the signed imbalance
    return round(12*(np.logaddexp(.5*d,-.5*d)-np.log(2)))

def signals(groups):
    ps=[1]*3;ts=[0]*3;total=1
    kld=cdf=power=spread=0.
    mapped=[]
    for n,pi,u,x,y,w in groups:
        m=x+y
        pool=m/(2*n)
        size=len(u)
        delta=float(pool@w-u@w)
        s=w.max()-w if delta< -1e-12 else w
        # alternative estimated from label-free pooled histogram
        l=np.log((m+2*u)/((2*n+2)*u))
        l=np.rint(5*l).astype(int);l=l-l.min()
        mapped.append((n,pi,u,x,y,s))
        for j,v in enumerate([s,l]):
            freq=np.bincount(v,weights=m).astype(int)
            ps[j]*=wedge.ways(tuple(freq),n)
            ts[j]+=int(v@x)
        base=split(tuple(np.bincount(w,weights=m).astype(int)),n)
        ps[2]*=sum(int(c)<<(96*rank(d)) for d,c in base)
        ts[2]+=rank(int((x-y)@w))
        total*=comb(2*n,n)
        dev=pool@((w-u@w)**2)
        power+=n*delta**2/max(1.e-14,dev)
        cdf+=n*(np.sqrt(pool)-np.sqrt(u))@(np.sqrt(pool)-np.sqrt(u))
        spread+=n*pool@((w-pool@w)**2)
        kld+=n*log(size)
    assert total<MASK and all(h%MASK==total for h in ps)
    prob=[((h>>(96*t))%MASK)/total for h,t in zip(ps,ts)]
    assert all(0<p<=1 for p in prob)
    return dict(orient=prob[0],profile=prob[1],undirected=prob[2],pooled_power=power,
                pooled_distance=cdf,kld=kld,spread=spread),mapped
