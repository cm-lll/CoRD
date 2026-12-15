"""Head/tail JS: let held-out pairs estimate a squared contrast and all other draws
estimate its curvature. Average exactly over which pairs are held out."""
import numpy as np
from scipy.special import rel_entr
from collections import Counter
if __package__:
    from research_branches.shape_allocation_20261213.estimator import parse,form,u_law
else:from estimator import parse,form,u_law

def cells(pair,frame):
    arr=np.asarray(pair)
    ids=np.repeat(frame['group'],8)
    pi=np.repeat(frame['pi'],8)
    assert arr.shape==(2,48) and ids.size==48
    for group in np.unique(ids):
        t=ids==group
        assert np.ptp(pi[t])==0
        x,y=[Counter(parse(k) for k in r[t]) for r in arr]
        a=form(next(iter(x)))
        law=u_law(a)
        assert set(x)|set(y)<=law.keys()
        for key,u in sorted(law.items()):
            yield (group,key,int(t.sum()),float(pi[t][0]),u,x[key],y[key])

def scale(p,q,pi):
    # Ratio between the entropy gap for one coordinate and (p-q)^2.
    h=-pi*np.log(pi)-(1-pi)*np.log1p(-pi)
    z=pi*p+(1-pi)*q
    approx=pi*(1-pi)/(2*h*np.maximum(z,1e-100))
    gap=(pi*rel_entr(p,z)+(1-pi)*rel_entr(q,z))/h
    return np.divide(gap,(p-q)**2,out=np.array(approx),where=np.abs(p-q)>1e-6*np.maximum(z,1e-90))
def products(x,y,n):
    return (x*(x-1)*(n-y)*(n-y-1),y*(y-1)*(n-x)*(n-x-1),-2*x*y*(n-x)*(n-y))
def split_score(x,y,n,pi,u,curvature):
    out=0.
    for (i,j),prod in zip(((2,0),(0,2),(1,1)),products(x,y,n)):
        a=np.clip(x-i,0,n-2)
        b=np.clip(y-j,0,n-2)
        out=out+prod*curvature(a,b,n-2,pi,u)
    return out/(n*(n-1))**2
