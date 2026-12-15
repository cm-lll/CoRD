"""Condition on pooled counts when deciding whether the paired rates differ."""
import math,itertools
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp,softmax
if __package__:from . import rates as r
else:import rates as r
@lru_cache(maxsize=10000)
def allocations(t):
    n=sum(t)//2
    def gen(i,left,x):
        if i==len(t)-1:
            if 0<=left<=t[i]:yield x+[left]
            return
        for j in range(max(0,left-sum(t[i+1:])),min(t[i],left)+1):
            yield from gen(i+1,left-j,x+[j])
    a=np.array(list(gen(0,n,[])))
    w=np.array([np.prod([math.comb(m,int(z)) for m,z in zip(t,x)],dtype=object)/math.comb(2*n,n) for x in a])
    assert abs(w.sum()-1)<1.e-10
    return np.column_stack([a,np.array(t)-a]),w
@lru_cache(maxsize=16000)
def pooled(u,t,ignore):
    lp,p,q,P=r.fit(u,ignore)
    a,w=allocations(t)
    res=np.zeros(5)
    for start in range(0,len(a),32):
        z=a[start:start+32]@lp.T
        res+=(w[start:start+32]@np.exp(z))@P
    assert np.min(res)>0
    return res
def obtain(pair,f,ignore=''):
    w,l,g,m2=r.details(pair,f,ignore)
    tot=[]
    for _,rows in itertools.groupby(r.pilot.cells(pair,f),key=lambda z:z[0]):
        z=sorted(rows,key=lambda row:row[4:])
        u=r.signature([row[4] for row in z])
        t=tuple(int(row[5]+row[6]) for row in z)
        tot.append(pooled(u,t,ignore))
    tot=np.array(tot)
    return np.column_stack((w,l,g,tot))
def fit(t,f):
    w=t[:,0]; l=t[:,1:6]; g=t[:,6:11]; z=t[:,11:16]
    rms=np.mean((2*np.array(f['pi'])-1.)**2)**.5
    b=(1.-rms)*np.ones(5)/5+rms*np.array([.25,.5,.25,0,0])
    ll=np.log(l/z)
    assert abs(ll[:,0]).max()<1e-7
    return w,l,g,z,b
def estimate(t,f,pool=1.,mass=.5,adjust=1.):
    w,l,g,z,b=fit(t,f)
    b[1:]*=(1.-mass)/b[1:].sum()
    b[0]=mass
    def mix(x):return pool*x+(1-pool)*(x@b)[:,None]
    d=mix(l)
    h=np.log(d)-adjust*np.log(mix(z))
    p=softmax(np.log(b.clip(1e-100))+h.sum(0))
    return float(w@(mix(g)/d)@p)
