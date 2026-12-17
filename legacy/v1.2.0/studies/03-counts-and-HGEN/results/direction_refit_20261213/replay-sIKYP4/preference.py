"""Conditional probability model with shared mass and two source-specific preferences.
Consumes only a pair of conditional draws, their shape allocation and the old guard.
"""
from functools import lru_cache
from itertools import groupby
import numpy as np
from scipy.special import xlogy,softmax,logsumexp
if __package__:from . import pilot
else:import pilot

def strengths(n):
    a=(1-np.cos((np.arange(n)+.5)*np.pi/n))/2
    # Probability families are mixtures, integrated on a Chebyshev grid.
    def rows(*v):
        mat=np.stack(v);return mat/mat.sum(axis=1,keepdims=True)
    prior=rows(np.ones(n),(1.-a)**6,a**6)
    h=rows(np.ones(n),(1.-a)**3,a**3,4*a*(1.-a))
    return a,prior,h
@lru_cache(32)
def mesh(u,n,flat):
    k=len(u)
    U=np.array(u)
    mass,pa,ph=strengths(n)
    # p = (1-a)U + a*e_i, v = (1-b)U + b*e_j. q = (1-h)*p + h*v.
    # h=0, h=1 and b=0 retained as atoms. Interior grid covers continuous changes.
    p=((1-mass[:,None,None])*U+mass[:,None,None]*np.eye(k)[None,:,:]).reshape(-1,k)
    v=np.vstack([U,p])
    h0=np.r_[0.,1.,mass]
    q=(p[:,None,None,:]+h0[None,None,:,None]*(v[None,:,None,:]-p[:,None,None,:])).reshape(-1,k)
    weights=np.full(k,1./k) if flat else U
    wa=np.kron(pa,weights[None,:])
    wb=np.zeros((len(pa)+1,len(v)))
    wb[0,0]=1.;wb[1:,1:]=wa
    wh=np.zeros((len(ph)+2,len(h0)))
    wh[0,0]=wh[1,1]=1.;wh[2:,2:]=ph
    pp=np.repeat(p,len(v)*len(h0),axis=0)
    assert np.all(q>0)
    return pp,q,np.log(pp),np.log(q),wa,wb,wh
def collapse(t,A,B,H):
    x=t.reshape(A.shape[1],B.shape[1],H.shape[1])@H.T
    y=B@x
    return (A@y.reshape(len(x),-1)).reshape(len(A),len(B),len(H))

@lru_cache(40000)
def grid(atoms,pi,n=8,flat=False):
    u,x,y=np.array(atoms).T
    p,q,lp,lq,A,B,H=mesh(tuple(u),n,flat)
    m=pi*p+(1-pi)*q
    contrast=(pi*(p*lp).sum(1)+(1.-pi)*(q*lq).sum(1)-xlogy(m,m).sum(1))
    cost=contrast/(-pi*np.log(pi)-(1.-pi)*np.log1p(-pi))
    ell=lp@x+lq@y
    shift=ell.max()
    l=np.exp(ell-shift)
    z=collapse(l,A,B,H)
    val=collapse(cost*l,A,B,H)
    val[:,:,0]=0.
    assert z.min()>0 and np.max(val-z)<1e-9 and val.min()>-1e-9
    return np.stack([z,val])*np.exp(shift)
def inputs(pair,frame,n=8,flat=False):
    parts=[];w=[]
    for _,r in groupby(pilot.cells(pair,frame),key=lambda row:row[0]):
        cells=list(r)
        atoms=tuple(sorted(t[4:] for t in cells))
        parts.append(grid(atoms,cells[0][3],n,flat));w.append(cells[0][2]/48.)
    return np.stack(parts),np.asarray(w)
def mass(a,b,h):
    weights=np.einsum('i,j,k->ijk',a,b,h)
    assert weights.min()>=0 and weights.sum()>0
    return weights/weights.sum()
def aggregate(cells,w,groups,prior,share):
    """Mix local and common parameters. Row g is a group, groups maps it to a graph."""
    prob=prior.ravel()
    ok=prob>0
    prob=prob[ok]
    t=cells.reshape(len(w),2,-1)[:,:,ok]
    l,z=t[:,0],t[:,1]
    l=share*l+(1.-share)*(l@prob)[:,None]
    z=share*z+(1.-share)*(z@prob)[:,None]
    if groups is None:
        obs=np.log(l).sum(axis=0)
        val=(w[:,None]*z/l).sum(axis=0)
    else:
        obs=np.zeros((int(groups.max())+1,len(prob)))
        val=np.zeros_like(obs)
        np.add.at(obs,groups,np.log(l))
        np.add.at(val,groups,w[:,None]*z/l)
    post=np.log(prob)+obs
    return logsumexp(post,axis=-1),np.sum(softmax(post,axis=-1)*val,axis=-1)
