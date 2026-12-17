"""Directional heterogeneity and family-wise protection from pooled samples."""
import numpy as np
if __package__:from . import amplitude,contrast,odds,wedge,exact
else:import amplitude,contrast,odds,wedge,exact
def protect(v,passed):
    return np.where(passed,v,np.minimum(.05,v))

def estimate(pair,fr):
    z=amplitude.estimate(pair,fr)
    z['pre_amp']=z.pop('previous')
    z['previous']=z.pop('new')
    groups=list(wedge.cells(pair,fr))
    aux,_=contrast.signals(groups)
    z.update(aux)
    data=odds.kernel(groups)
    x,w,h=z['unprotected'],z['weight'],z['half']
    H=fr['H']
    q=aux['orient']
    pi=np.array(fr['pi'])
    A=np.prod(4*pi*(1-pi))
    def mix(sign=.5,share=.75):
        def model(fraction,spike):
            return H*odds.aggregate(data,0.,spike,fraction,sign)[0]
        v,l,l0=model(share,0.),model(0.,0.),model(0.,1.)
        adj=h+(1-A)*(v-l)+.5*A*(v-l0)
        return float(np.clip(x+(1-w)*(.5*(1-q)*(v-x)+q*(adj-x)),0,H))
    raw=mix()
    z.update(mix_raw=raw,affinity=A,positive_raw=mix(1.),independent_raw=mix(.5,0.),
             pstar=min(z['pa']/.25,z['pb']/.20,z['wp']/.35,z['undirected']/.20),
             allocation=H*(1+aux['spread'])**2 if H>.05 else 0.)
    return z

def guard(t):
    # Normalization only uses pooled observations. The family is fixed per trial.
    num=t.allocation.fillna(0.)
    den=num.groupby(t.trial).transform('sum')
    t['threshold']=.05*num/den.where(den>0,1.)
    assert (t.groupby('trial').threshold.sum()<=.05+1.e-12).all()
    new=lambda a:protect(a,(t.threshold>0)&(t.pstar<=t.threshold))
    t['new']=new(t.mix_raw)
    t['same_sign']=new(t.positive_raw)
    t['no_share']=new(t.independent_raw)
    t['half_new']=new(t.half)
    t['prev_weighted']=new(t.unprotected)
    t['strict9']=protect(t.mix_raw,(t.threshold>0)&(t.pstar<=t.threshold/9))
    t['new_equal']=protect(t.mix_raw,t.pstar<=.05/exact.FAMILY)
    t['same_rule']=protect(t.mix_raw,t[['pa','pb','wp']].min(axis=1)<=amplitude.CUT)
    return t
def single(pair,fr):
    # No unlabeled panel available: use the predefined equal-share fallback.
    z=estimate(pair,fr)
    z['new']=float(protect(z['mix_raw'],z['pstar']<=.05/exact.FAMILY))
    return z
