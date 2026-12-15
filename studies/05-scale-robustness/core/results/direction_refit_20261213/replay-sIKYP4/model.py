"""Integrate a common replacement probability over conditional multinomial groups.
Only observable inputs are the two conditional samples and their allocation frame.
"""
import itertools
from functools import lru_cache
from collections import Counter
from math import log
import numpy as np
from scipy.special import gammaln,logsumexp,roots_jacobi,xlogy,softmax
if __package__:
    from research_branches.shape_allocation_20261213.estimator import parse,form,u_law
else:
    from estimator import parse,form,u_law

P_STRENGTH=(.25,2.,16.,np.inf)
V_STRENGTH=(.5,np.inf)
LAM=np.array([0.,.0625,.125,.25,.5,.75,1.])
@lru_cache(30000)
def quadrature(fraction,total,hit,size,order):
    if np.isinf(total):return np.array([fraction]),np.ones(1)
    x,w=roots_jacobi(order,(1-fraction)*total+size-hit-1,fraction*total+hit-1)
    return (x+1)/2,w/w.sum()
def logmoment(counts,u,strength):
    if np.isinf(strength):return counts@np.log(u)
    param=strength*u
    return (gammaln(param+counts)-gammaln(param)).sum(axis=1)+gammaln(strength)-gammaln(strength+counts.sum(1))
@lru_cache(25000)
def integral_inputs(atoms,order):
    u,x,y=np.asarray(atoms).T
    x=x.astype(int);y=y.astype(int)
    assert x.sum()==y.sum() and np.all(u>0) and abs(sum(u)-1)<1.e-10
    z=np.asarray(list(itertools.product(*(range(i+1) for i in y))),int)
    pool=x+y-z
    logc=(gammaln(y+1)-gammaln(y-z+1)-gammaln(z+1)).sum(1)
    l=xlogy(z.sum(1)[:,None],LAM)+xlogy((y-z).sum(1)[:,None],1-LAM)
    A=P_STRENGTH;B=V_STRENGTH
    # Factor the integrand into conjugate posterior mixtures.
    def beta_inputs(counts,strength):
        E=[];T=[];S=[]
        for tau in strength:
            E.append(logmoment(counts,u,tau))
            inputs=[quadrature(a,tau,h,n,order) for row,n in zip(counts,counts.sum(1)) for a,h in zip(u,row)]
            v,w=map(lambda t:np.array(t).reshape(len(z),len(u),-1),zip(*inputs))
            T.append(v);S.append(w)
        return np.array(E),T,S
    ex,xx,wx=beta_inputs(pool,A);ey,yy,wy=beta_inputs(z,B)
    logw=ex[:,None,:,None]+ey[None,:,:,None]+logc[None,None,:,None]+l
    logev=logsumexp(logw,axis=2)
    return logev,np.exp(logw-logev[:,:,None,:]),xx,wx,yy,wy
@lru_cache(25000)
def cell(atoms,pi,order):
    ev,w,xx,wx,yy,wy=integral_inputs(atoms,order)
    out=np.zeros_like(ev)
    entropy=-pi*log(pi)-(1-pi)*np.log1p(-pi)
    for a,x in enumerate(xx):
        for b,v in enumerate(yy):
            r=x[:,:,:,None,None]
            q=r+(v[:,:,None,:,None]-r)*LAM[1:]
            m=pi*r+(1.-pi)*q
            gap=pi*r*np.log(r)+(1-pi)*q*np.log(q)-m*np.log(m)
            vals=np.einsum('zkijl,zki,zkj->zl',gap,wx[a],wy[b])
            out[a,b,1:]=(vals*w[a,b,:,1:]).sum(axis=0)/entropy
    assert np.isfinite(out).all() and out.min()>-1.e-9 and out.max()<1+1.e-8
    return ev,out
def prepare(pair,f,order=8):
    inp=np.asarray(pair)
    idx=np.repeat(f['group'],8)
    prob=np.repeat(f['pi'],8)
    assert inp.shape==(2,48) and len(idx)==48
    weights=[];evidence=[];means=[]
    for g in np.unique(idx):
        selection=idx==g
        n=int(selection.sum())
        left,right=(Counter(map(parse,row[selection])) for row in inp)
        shape=form(next(iter(left)))
        assert all(form(k)==shape for k in set(left)|set(right))
        law=u_law(shape)
        assert set(left)|set(right)<=set(law)
        key=tuple(sorted((u,left[k],right[k]) for k,u in law.items()))
        pi=prob[selection][0]
        ev,mean=cell(key,pi,order)
        weights.append(n/48)
        evidence.append(ev)
        means.append(mean)
    return np.asarray(weights),np.array(evidence),np.array(means)
def predict(stats,H):
    w,ev,val=stats
    pred={}
    def reducer(a,b):
        return np.sum(softmax(a)*b)
    # Fit group-specific p dispersion locally. Share renewal propensity and donor concentration.
    em=logsumexp(ev,axis=1)-np.log(ev.shape[1])
    vm=(softmax(ev,axis=1)*val).sum(1)
    for k,zero in [('shared',.25),('flat',1/7),('spike',.5)]:
        prior=np.log([zero]+[(1-zero)/6]*6)
        score=em.sum(0)+prior
        group_mean=np.einsum('i,ijk->jk',w,vm)
        pred[k]=reducer(score,group_mean)
        if k=='shared':
            pred['null_post']=softmax(score)[:,0].sum()
            pred['separate']=sum(h*reducer(e+prior,m) for h,e,m in zip(w,em,vm))
            pred['allshared']=reducer(ev.sum(0)+prior,np.einsum('i,ijkl->jkl',w,val))
            pred['toward']=reducer(score[-1],group_mean[-1])
            pred['diffuse']=reducer(score[0],group_mean[0])
            pred['mean_lambda']=(softmax(score)*LAM).sum()
    return {k:float(v if k in ('mean_lambda','null_post') else v*H) for k,v in pred.items()}
def score(pair,frame,order=8):
    return predict(prepare(pair,frame,order),frame['H'])
