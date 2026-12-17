"""Conditional polynomial Jensen gaps. No trained classifier or graph identifiers."""
from math import comb
from functools import lru_cache
import numpy as np
from scipy.special import rel_entr
from numpy.polynomial import Polynomial as Poly
L2=np.log(2.)
R=8
@lru_cache(None)
def coeff(n=R):
    # T_n(1-2x). Remainder = [1-T_n(1-2x)]/(2 n^2 x).
    u=Poly([1,-2])
    f,g=Poly([1]),u
    for _ in range(n-1):f,g=g,2*u*g-f
    assert g.coef[0]==1 and g.coef[1]==-2*n*n
    return np.array([0,0]+[g.coef[j]/(2*n*n*j*(j-1)*L2) for j in range(2,n+1)])
@lru_cache(None)
def grid(n=R):
    a=np.array([[comb(i,k)/comb(n,k) for k in range(n+1)] for i in range(n+1)])
    return a
def lookup(pi):
    """Table of scores by pair of within-block counts for each key."""
    p=np.arange(R+1)[:,None]/R
    q=p.T
    m=pi*p+(1-pi)*q
    plug=(pi*rel_entr(p,m)+(1-pi)*rel_entr(q,m))/L2
    fe=np.zeros_like(m)
    occ=fe.copy()
    for k in range(2,R+1):
        t=np.array([comb(k,j)*pi**j*(1-pi)**(k-j) for j in range(k+1)])
        def score(A):
            return pi*A[:,k,None]+(1-pi)*A[None,:,k]-(A[:,:k+1]*t)@A[:,k::-1].T
        fe+=coeff()[k]*score(grid())
        occ+=score(grid()[::-1])/(k*(k-1)*L2)
        if k==2:quad=score(grid())/L2
    z=np.array([fe,occ,quad,plug])
    z[:,0,0]=0
    return z
def expectation(p,q,pi):
    m=pi*p+(1-pi)*q
    ev=lambda f:np.sum(pi*f(p)+(1-pi)*f(q)-f(m))
    w=ev(Poly(coeff()))
    occ=sum(ev(lambda x:(1-x)**j)/(j*(j-1)*L2) for j in range(2,R+1))
    quad=ev(lambda x:x*x/L2)
    return np.array([w,occ,quad])
def contribution(x,y,tab,perm):
    """Paired swap test. Columns index independent orientations, first is observed."""
    n,R=x.shape
    xy=np.hstack((x,y))
    order=xy.argsort(axis=1,kind='stable')
    z=np.take_along_axis(xy,order,axis=1)
    loc=np.c_[np.zeros(n,dtype=int),np.cumsum(z[:,1:]!=z[:,:-1],axis=1)]
    cnt=np.zeros((n,2*R,2*R),dtype=np.float32)
    cnt[np.arange(n)[:,None],loc,order]=1
    a=(cnt@perm).astype(np.int16)
    b=cnt.sum(axis=2,keepdims=True).astype(np.int16)-a
    return np.stack([m[a,b].sum(1) for m in tab],axis=-1)
def verify():
    from scipy.stats import binom
    for p,q,pi in [(.2,.6,.5),(.01,.92,.3),(.4,.4,.98),(.1,.1,.03),(.0,1.,.2)]:
        tab=lookup(pi)
        pdf=lambda p:binom.pmf(np.arange(R+1),R,p)
        y=pdf(p)@(tab+tab[:,::-1,::-1])@pdf(q)
        np.testing.assert_allclose(y[:3],expectation(np.array([p,1-p]),np.array([q,1-q]),pi),rtol=0,atol=1.e-12)
    t=np.linspace(0,1,10001)
    r=Poly(coeff()).deriv(2)(t)*L2*t
    assert r.min()>-1.e-9 and r.max()<1+1.e-9
    print('Exact binomial enumeration and curvature passed.',flush=True)
if __name__=='__main__':verify()
