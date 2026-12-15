"""Partial pooling in the law of group replacement. No graph ID, true cell probability or scenario."""
import numpy as np
from scipy.special import logsumexp,softmax
if __package__:from . import model as m
else:import model as m

def integrate(stats,H):
    weight,ev,js=stats
    w=weight[:,None,None]
    ell=logsumexp(ev,axis=1)-np.log(ev.shape[1])
    cost=(softmax(ev,axis=1)*js).sum(axis=1)
    local=ell-ell.max(axis=(1,2),keepdims=True)
    f=np.exp(local)
    def pooled(fraction,axes,off=1/7):
        base=np.full((1,1,len(m.LAM)),(1-off)/(len(m.LAM)-1))
        base[:,:,0]=off
        prior=np.broadcast_to(base,(1,f.shape[1],f.shape[2]))/f.shape[1]
        def blend(arr):
            avg=(arr*prior).sum(axes,keepdims=True)/prior.sum(axes,keepdims=True)
            return fraction*arr+(1-fraction)*avg
        denom=blend(f)
        posterior=softmax(np.log(prior)+(np.log(denom)).sum(axis=0,keepdims=True))
        num=blend(cost*f)
        return float(np.sum(posterior*w*num/denom)*H)
    out={}
    for k,a in [('both',(1,2)),('amount',(2,)),('style',(1,))]:
        for s,h in [('half',.5),('none',0.)]:
            out[k+'_'+s]=pooled(h,a)
    out['all']=pooled(1.,(1,2))
    out['mid']=pooled(.5,(1,2),.25)
    out['pool75']=pooled(.75,(1,2))
    out['low']=pooled(.25,(1,2))
    return out

def score(pair,frame,order=8):
    return integrate(m.prepare(pair,frame,order),frame['H'])
