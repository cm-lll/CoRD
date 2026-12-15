"""Symmetric atomwise Bayes risk projection with exact conditional null centering."""
from functools import lru_cache
from math import comb
import numpy as np
from scipy.special import rel_entr,roots_jacobi,betaln
if __package__:
    from .estimator import MASK,form,u_law,parse
else:from estimator import MASK,form,u_law,parse
@lru_cache(maxsize=4000)
def rule(n,u,order):
    pts=[];wt=[]
    for x in range(n+1):
        v,w=roots_jacobi(order,n-x-u,x+u-1)
        pts.extend((v+1)/2)
        wt.append(w/w.sum())
    k=np.arange(n+1)
    m=betaln(u+k,n-k+1-u)-betaln(u,1-u)
    return np.array(pts),np.array(wt),m
@lru_cache(maxsize=32)
def blocks(n):
    c=np.array([comb(n,x) for x in range(n+1)],float)
    return [(x,t-x,c[x]*c[t-x]) for t in range(2*n+1)
            for x in [np.arange(max(0,t-n),min(t,n)+1)]]
@lru_cache(maxsize=4500)
def table(n,pi,u,order=20):
    assert 0<u<1 and 0<pi<1
    v,w,logbeta=rule(n,u,order)
    m=pi*v[:,None]+(1-pi)*v[None,:]
    mat=pi*rel_entr(v[:,None],m)+(1-pi)*rel_entr(v[None,:],m)
    normal=-pi*np.log(pi)-(1-pi)*np.log1p(-pi)
    post=np.einsum('iajb,ia,jb->ij',mat.reshape(n+1,order,n+1,order),w,w,optimize=True)/normal
    centered=post.copy()
    for x,y,h in blocks(n):
        # H(x|x+y)/prior_predictive(x,y) proportional to reciprocal beta moments.
        inv=-logbeta[x]-logbeta[y]
        z=np.exp(inv-inv.max())
        centered[x,y]-=z*((h@post[x,y])/(h@z))
        assert abs(h@centered[x,y])/h.sum()<1.e-10
    return centered,post
def project(pair,f,full=True,order=20):
    values=np.asarray(pair)
    pi=np.repeat(f['pi'],8)
    groups=np.repeat(f['group'],8)
    assert values.shape==(2,48) and groups.size==48
    items=[]
    for g in np.unique(groups):
        ix=np.where(groups==g)[0]
        n=len(ix)
        keys,code=np.unique(values[:,ix],return_inverse=True)
        v=(np.arange(len(keys))[:,None,None]==code.reshape(2,n)).astype(float)
        U=u_law(form(parse(keys[0])))
        tabs=[table(n,pi[ix[0]],U[parse(key)],order) for key in keys]
        items.append((ix,n,v,tabs))
    def stat(mask):
        out=np.zeros((2,mask.shape[1]))
        for ix,n,v,t in items:
            r=(v[:,0]@mask[ix]+v[:,1]@(1-mask[ix])).astype(int)
            q=v.sum((1,2)).astype(int)[:,None]-r
            for k,(tab,post) in enumerate(t):
                out[0]+=n*tab[r[k],q[k]]
                out[1]+=n*post[r[k],q[k]]
        return out*(f['H']/48)
    out=stat(MASK if full else MASK[:,:1])
    if not full and out[0,0]>.05:out=stat(MASK)
    raw=out[0,0]
    p=np.mean(out[0]>=raw-1e-10) if out.shape[1]>1 else None
    est=float(np.clip(raw,0.,f['H']))
    if est>.05 and p>.001:est=.05
    return dict(projected=est,proj_raw=raw,proj_p=p,posterior=float(np.clip(out[1,0],0.,f['H'])))
def test():
    from scipy.stats import binom
    error=[];convergence=[]
    for n in [8,16,24,32,40,48]:
        for u in [.01,.2,.5,.9]:
            for pi in [.02,.37,.5,.95]:
                a,b=table(n,pi,u)
                np.testing.assert_allclose(a,table(n,1-pi,u)[0].T,atol=1e-10)
                d=table(n,pi,u,40)[0]
                convergence.append(np.max(np.abs(a-d)))
                for p in [0.,.001,.2,.5,.91,1.]:
                    v=binom.pmf(np.arange(n+1),n,p)
                    error.append(abs(v@a@v))
    print('max null expectation',max(error),'max table entry quadrature sensitivity',max(convergence))
    assert max(error)<1.e-10
if __name__=='__main__':test()
