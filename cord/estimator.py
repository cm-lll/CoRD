"""CoRD, finite-sample correction for equal observation budgets.
Inputs: histograms with canonical integer tuple keys, positive integer counts.
No graph labels, exact laws, training data or feasible-state enumeration.
"""
from functools import lru_cache
import math
import numpy as np
from scipy.special import xlogy, digamma, gammaln
import forms
LN2=math.log(2)

def llr(p,q,pi):
    m=pi*p+(1-pi)*q
    return (pi*xlogy(p,p)+(1-pi)*xlogy(q,q)-xlogy(m,m))/LN2

@lru_cache(4)
def penalties(size):
    # Damped entropy correction; Grassberger, arXiv:2111.11175.
    # For a=.75 the integral term times k is <= a^k.
    a=.75
    k=np.arange(1,size+1,dtype=float)
    v=k*(np.log(k)-digamma(k))
    j=math.log1p(a)
    for i in range(1,min(size,128)+1):
        v[i-1]-=i*((-1)**i)*j
        j=a**i/i-j
    return np.r_[0.,v]

def group_data(x,y):
    N=sum(x.values())
    if N<=0 or N!=sum(y.values()) or any(v<=0 or not isinstance(v,(int,np.integer)) for d in (x,y) for v in d.values()):
        raise ValueError("Provide positive integer frequencies and equal nonzero sample sizes")
    d,e=forms.cells(x),forms.cells(y)
    groups=sorted(d.keys()|e.keys())
    rows=[];a=[];b=[]
    for g in groups:
        l=d.get(g,{});r=e.get(g,{})
        n=sum(l.values());m=sum(r.values())
        a.append(n);b.append(m)
        if n*m==0:continue
        ks=sorted(l.keys()|r.keys())
        if len(ks)==1: continue
        for k in ks: rows.append((l.get(k,0),r.get(k,0),n,m))
    return N,np.array(a,int),np.array(b,int),np.array(rows,dtype=int).reshape(-1,4)

def logchoose(n,k):
    return gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
def null_cost(l,r,n,m,pi,mass):
    """Hypergeometric conditional null for the empirical score per cell, with second order expansion on large margins."""
    s=l+r;h=n+m
    lo=np.maximum(0,s-m)
    width=np.minimum(s,n)-lo
    # E[(x/n - (s-x)/m)^2 | margins] = s*(h-s)/(nm(h-1))
    ans=mass*pi*(1-pi)*h*(h-s)/(2*LN2*n*m*(h-1))
    use=(width<=64)&(width>0)
    if use.any():
        pos=np.flatnonzero(use)
        w=width[use]
        j=np.repeat(pos,w+1)
        k=lo[j]+np.arange(j.size)-(np.cumsum(w+1)-w-1).repeat(w+1)
        pr=np.exp(logchoose(n[j],k)+logchoose(m[j],s[j]-k)-logchoose(h[j],s[j]))
        ans[pos]=mass[pos]*np.bincount(j,weights=pr*llr(k/n[j],(s[j]-k)/m[j],pi[j]),minlength=len(l))[pos]
    return np.maximum(ans,0.)
def missing(l,r,n,m):
    """Probability the empirical occupied side receives all s labels, under equal within-group profiles."""
    k=l+r
    both=l*r>0
    q=np.zeros_like(l,dtype=float)
    a=np.where(l==0,m,n)
    sub=~both
    q[sub]=np.exp(logchoose(a[sub],k[sub])-logchoose((m+n)[sub],k[sub]))
    return np.clip(q,0,1)

def combine(raw,noise,base,cap=1.0):
    weight = 1.0 if raw <= noise else noise / raw
    # Project only after summing the contributions. Never threshold at 0.05.
    value=np.clip(raw-((1-weight)*base+weight*noise),0.,cap)
    return dict(new=float(value),raw=float(raw),noise=float(noise),base=float(base),
                weight=float(weight),pooled=float(np.clip(raw-noise,0,cap)),
                unpooled=float(np.clip(raw-base,0,cap)))

def estimate(x,y):
    N,a,b,rows=group_data(x,y)
    rho=np.minimum(a,b).sum()/N
    raw=llr(a/N,b/N,.5).sum()
    delta=(a/N*(b/(a+b))).sum()
    g=penalties(2*N)
    base=((g[a]+g[b]-g[a+b]).sum()-delta)/(2*N*LN2)
    n0=np.full_like(a,N)
    noise=null_cost(a,b,n0,n0,np.full(len(a),.5),np.ones(len(a))).sum()
    B=combine(raw,noise,base)
    out={'B':B,'overlap':float(rho)}
    l,r,n,m=rows.T
    shared=(l*r>0)
    exposure=np.abs(n-m)/(n+m)
    support=shared+exposure*missing(l,r,n,m)
    for arm in ['obs','matched']:
        if arm=='obs':
            pi=n/(n+m)
            mass=(n+m)/(2*N)
            cap=1-B['new']
        elif rho>0:
            pi=np.full(len(l),.5)
            mass=np.minimum(n,m)/(N*rho)
            cap=1.
        else:
            out[arm]=None
            continue
        raw=mass@llr(l/n,r/m,pi)
        risk=null_cost(l,r,n,m,pi,mass)
        R=risk.sum()
        z=combine(raw,R,risk@support,cap)
        z['no_exposure']=combine(raw,R,risk@shared,cap)['new']
        out[arm]=z
    out['J']=B['new']+out['obs']['new']
    return out

