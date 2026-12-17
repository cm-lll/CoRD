"""Learned prior and held-out posterior calculations for conditional JS."""
import json
import numpy as np
from scipy.special import softmax
if __package__:from . import preference as m,learn
else:import preference as m,learn
PARAMS={k:np.array(v) for k,v in json.loads((learn.D/'params.json').read_text()).items()}
BASE=learn.basis()
METHODS=['shared','free','no_private','no_common','local_only','full_pool','no_skew','no_history','exclude']
def prior(frame,key='all'):
    # Only the ablation 'exclude' supplies a specific dataset.
    x=np.sqrt(np.mean((2*np.asarray(frame['pi'])-1)**2))
    return np.array([1-x,x])@PARAMS[key]
def calc(stats,w,pop,local=BASE,mix=.75,detail=False):
    l,c=stats.reshape(len(w),2,-1).transpose(1,0,2)
    # Densities are probabilities of ordered sequences, combinatorial terms cancel.
    likelihood=mix*l+(1.-mix)*(l@local)[:,None]
    logjoint=np.full(len(pop),-np.inf)
    ok=pop>0
    logjoint[ok]=np.log(pop[ok])+np.log(likelihood[:,ok]).sum(0)
    post=softmax(logjoint)
    r=post[None,:]/likelihood
    # Linear functional for any group feature integrated against its likelihood.
    factors=mix*r+(1-mix)*local[None,:]*r.sum(1,keepdims=True)
    val=np.sum(factors*c,axis=1)
    np.testing.assert_allclose((factors*l).sum(1),1.,rtol=0,atol=1e-9)
    if detail:return factors,val
    return float(w@val)
def reduced(stats,w,pop,axis,index):
    def keep(v):
        a=v.copy().reshape(3,4,6)
        if axis==1:a[:,np.arange(4)!=index,:]=0.
        if axis==2:a[:,:,np.arange(6)!=index]=0.
        return a.ravel()/a.sum()
    return calc(stats,w,keep(pop),keep(BASE))
def estimate(pair,frame,guard,bank,fine=False):
    stats,w=m.inputs(pair,frame)
    pop=prior(frame)
    av=calc(stats,w,pop)
    h=frame['H']
    out=dict(free=av,no_private=reduced(stats,w,pop,1,0),no_common=reduced(stats,w,pop,2,1),
             local_only=calc(stats,w,pop,mix=0.),full_pool=calc(stats,w,pop,mix=1.),
             no_skew=calc(stats,w,PARAMS['unconditional'][0]),no_history=calc(stats,w,BASE),
             exclude=calc(stats,w,prior(frame,bank)))
    assert all(-1e-10<=a<=1+1e-10 for a in out.values())
    cap=.05 if guard>.001 else 1.
    out={k:min(cap if k!='free' else 1.,max(0.,h*a)) for k,a in out.items()}
    out['shared']=min(out['free'],cap)
    if fine:
        alt,w2=m.inputs(pair,frame,n=16)
        out['refined']=h*calc(alt,w2,pop)
    return out
