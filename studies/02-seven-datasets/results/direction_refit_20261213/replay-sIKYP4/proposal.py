"""Frozen probability model. Pair and frame are the only score inputs.
The signed split alternative uses disjoint observations to learn and score a curvature.
"""
import numpy as np
from functools import lru_cache
from itertools import groupby
from scipy.special import softmax,logsumexp,xlogy
if __package__:from . import model, pilot
else:import model,pilot
@lru_cache(512)
def rule(u,n):
    # Integrate over enriched key and enrichment mass. Arcsine measure, Gauss-Chebyshev nodes.
    a=np.asarray(u)
    t=(1-np.cos((np.arange(n)+.5)*np.pi/n))*.5
    points=(1.-t[None,:,None])*a[None,None,:]+t[None,:,None]*np.eye(len(u))[:,None,:]
    points=points.reshape(-1,len(u))
    return points,np.log(points),np.log(np.repeat(a,n)/n)
def gap(p,q,pi):
    m=pi*p+(1.-pi)*q
    return (pi*xlogy(p,p)+(1.-pi)*xlogy(q,q)-xlogy(m,m))/(-pi*np.log(pi)-(1.-pi)*np.log1p(-pi))
def anchored(u,x,y,pi,order):
    p,lp,lw=rule(u,order)
    z=np.array(u)
    def side(x,y,pi):
        w=lw+lp@x
        return logsumexp(w)+np.log(z)@y,softmax(w)@gap(p,z,pi)
    return side(x,y,pi),side(y,x,1.-pi)
def old_component(data):
    # Same grid and sharing probability as preceding algorithm, calculate evidence as well.
    logev=np.stack([v[0] for v in data])
    scores=np.stack([v[1] for v in data])
    ell=logsumexp(logev,axis=1)-np.log(logev.shape[1])
    null_log=ell[:,0,0].sum()
    cost=(softmax(logev,axis=1)*scores).sum(axis=1)
    shift=ell.max(axis=(1,2),keepdims=True)
    f=np.exp(ell-shift)
    denom=.5*(f+f.mean((1,2),keepdims=True))
    num=f*cost
    num=.5*(num+num.mean((1,2),keepdims=True))
    z=np.log(denom).sum(axis=0)
    logz=logsumexp(z)-np.log(z.size)+shift.sum()
    mean=(softmax(z)[None,:,:]*num/denom).sum(axis=(1,2))
    return logz,null_log,mean,logev
def spec(z,order=32,diagnose=True):
    pair,f=z
    rows=[]
    for _,g in groupby(pilot.cells(pair,f),key=lambda r:r[0]):
        sub=list(g)
        u=tuple(t[4] for t in sub)
        x=np.array([t[5] for t in sub]);y=np.array([t[6] for t in sub])
        n,pi=sub[0][2:4]
        e=model.cell(tuple(sorted(zip(u,x.tolist(),y.tolist()))),pi,8)
        rows.append((sub,u,x,y,n,pi,e))
    logf,log0,m0,lev=old_component([z[-1] for z in rows])
    weight=np.array([r[4]/48 for r in rows])*f['H']
    def mix(uniform=False,resolution=order):
        logs=[];components=[]
        for sub,u,x,y,n,pi,e in rows:
            v=(1./len(u),)*len(u) if uniform else u
            a,b=anchored(v,x,y,pi,resolution)
            logs.append((a[0],b[0]));components.append((a[1],b[1]))
        la,lb=np.sum(logs,axis=0)
        log=np.array([logf,log0,la,lb])
        prior=np.array([6.,2.,1.,1.])
        post=softmax(log+np.log(prior))
        heads=np.array([[v.sum() for v in group] for group in components])
        old=weight@m0
        value=np.r_[old,0.,weight@heads]
        return post@value,log,post,value,components
    new,logs,post,val,terms=mix()
    info={'raw':new,'pool_check':val[0],'post_flex':post[0],'post_null':post[1],
          'post_left':post[2],'post_right':post[3]}
    if diagnose:
        # Ablations condition on alternatives, renormalizing remaining prior weights.
        info.update(no_head=softmax(logs[:2]+np.log([6.,2.]))@val[:2],
                    no_tie=softmax(logs[[0,2,3]]+np.log([6.,1.,1.]))@val[[0,2,3]],
                    anchor_only=softmax(logs[2:])@val[2:],flat_anchor=mix(True)[0],
                    check64=mix(resolution=64)[0])
        def split_k(a,b,n,pi,u):
            return pilot.scale((a+.5)/(n+1.),(b+.5)/(n+1.),pi)
        def signed_slope(x,y,n,pi,u):
            a=(np.clip(x-1,0,n-1)+u)/(n)
            b=(np.clip(y,0,n-1)+u)/(n)
            return x*(n-y)*pilot.scale(a,b,pi)*(a-b)
        terms0=np.array([r[2:] for z0 in rows for r in z0[0]])
        n,pi,u,x,y=terms0.T
        vv=pilot.split_score(x,y,n,pi,u,split_k)
        one=(signed_slope(x,y,n,pi,u)+signed_slope(y,x,n,1-pi,u))/n**2
        info.update(split_unclipped=f['H']*(n@vv)/48,slope_unclipped=f['H']*(n@one)/48)
    assert -.0000001<=new<=f['H']+1e-10
    return info,(rows,terms,m0,weight,post)

def assess(pair,f,pval,raw_old):
    info,_=spec((pair,f))
    assert abs(info['pool_check']-raw_old)<1.e-10
    cap=min(.05 if pval>.001 else 1.,f['H'])
    for k in ['no_head','no_tie','anchor_only','flat_anchor']:
        info[k]=min(cap,max(0.,info[k]))
    info['candidate']=min(cap,max(info['raw'],0.))
    for k in ('split','slope'):info[k]=min(cap,max(0.,info[k+'_unclipped']))
    return info
