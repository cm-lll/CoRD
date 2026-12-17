"""Average half counts over allocations with the same observed real wedge total."""
import numpy as np
from scipy.special import gammaln,logsumexp,expit
if __package__:
    from . import exact, wedge
else:
    import exact, wedge

CUT=.05/(3*exact.FAMILY)
def tilt_evidence(groups):
    # Conditional on an opportunity-driven generated side, compare a common
    # slope in X against independent, saturated half-count models in X.
    beta=np.linspace(-4.,4.,81)
    ll=-.5*beta**2
    ll-=logsumexp(ll)
    free=0.
    for n,pi,u,x,y,w in groups:
        assert n==int(x.sum())==int(y.sum())
        lp=np.log(u)[:,None]+w[:,None]*beta
        ll+=x@(lp-logsumexp(lp,axis=0))
        free+=gammaln(len(x)*.5)-gammaln(len(x)*.5+n)+(gammaln(.5+x)-gammaln(.5)).sum()
    return float(expit(logsumexp(ll)-free))

def estimate(pair,fr):
    z=exact.estimate(pair,fr)
    z['previous']=z.pop('new')
    groups=list(wedge.cells(pair,fr))
    wp=wedge.test(groups)
    p,q=(z['ptest'],z['ptestdir']) if z['tested'] else exact.tests(pair,fr)
    confidence=tilt_evidence(groups)
    x,w,h=z['raw_hybrid'],z['mix'],z['half']
    weight=w*confidence
    assert 0<=weight<=1+1e-10
    sym,rb,_,one=wedge.estimate(groups)[:,0]*fr['H']
    mix=lambda a:x+weight*(a-x)
    v=mix(rb)
    ok=min(p,q,wp)<=CUT
    protect=lambda a:a if ok else min(.05,a)
    old=x-w*max(0.,x-max(.05,h))
    z.update(new=protect(v),half_three=protect(h),prev_three=protect(old),
             raw_three=protect(x),no_wedge_test=v if min(p,q)<=exact.CUT else min(.05,v),
             no_averaging=protect(mix(h)),symmetric_rb=protect(mix(sym)),
             generated_only=protect(mix(one)),unprotected=v,
             averaged=protect(rb),rb_raw=rb,weight=weight,
             wp=wp,pa=p,pb=q,confidence=confidence,
             allnine=v if min(p,q,wp)<=CUT/9 else min(.05,v))
    return z
