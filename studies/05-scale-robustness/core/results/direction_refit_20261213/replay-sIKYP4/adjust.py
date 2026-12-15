"""A single correction for partial structure matching. No branch uses bank, intervention or true JS."""
import numpy as np
from scipy.special import xlogy, gammaln, softmax
import proposal
import estimator
from extract import observed

def jeffreys(x):
    """Integrated ordered sample likelihood, Dirichlet(1/2,...,1/2)."""
    a=len(x)*.5
    return gammaln(a)-gammaln(a+x.sum())+(gammaln(.5+x)-gammaln(.5)).sum()

def core(rows):
    """Each row contains only sufficient counts, allocation data and old group score."""
    scores=[]; logs=[]; disparity=[]
    for r in rows:
        x,y,u=(np.fromstring(r[k],sep=',') for k in ('x','y','u'))
        n=r['n']; pi=r['pi']
        assert len(x)==len(y)==len(u) and x.sum()==y.sum()==n
        assert min(u)>0 and abs(u.sum()-1)<1e-10 and 0<pi<1
        jx,jy=jeffreys(x),jeffreys(y)
        ey=xlogy(y,u).sum()
        logs.append([jx+ey,jeffreys(x+y),jx+jy,xlogy(x,u).sum()+ey])
        # Integrate before pooling across repeated selections of DISTINCT groups.
        disparity.append(n*(2*pi-1)**2/48)
        supported=((pi>.5 and x.max()==n) or (pi<.5 and y.max()==n))
        def gap(p,q):
            return proposal.gap(p/p.sum(),q/q.sum(),pi).sum()
        scores.append([r['mass'],r['shared'],gap(x,y),gap(x+.5,y+.5),gap(x+.5,u),gap(x,u),supported])
    post=softmax(np.sum(logs,axis=0))
    weight=post[0]
    mass,s,d,h,anchored,unsmoothed,pure=np.asarray(scores).T
    assert np.all(s>=-1e-10) and np.all(s<=1+1e-10)
    soft=weight*(1.-s)
    boundary=sum(disparity)**2*pure
    def combine(a):return (1-boundary)*a+boundary*d
    blended=(1-soft)*s+soft*anchored
    return weight, boundary, soft, dict(old=s,hybrid=combine(blended),half=h,empirical=d,
          average=(s+h)/2,anchor_only=blended,edge_only=combine(s),
          no_smoothing=combine(s+soft*(unsmoothed-s)),no_anchor=combine(s+soft*(h-s)),
          always_anchor=combine(anchored),no_edge_weight=combine(s+weight*(anchored-s)))
def score(pair,frame):
    """In-project entry. Pass only the existing two sets of 48 keys and allocation."""
    g=estimator.read(pair,frame,True,True)['poly_p']
    rr=[r for _,_,r in observed(pair,frame)]
    prob,boundary,soft,vals=core(rr)
    w=[r['mass'] for r in rr]
    raw=float(np.dot(w,vals['hybrid']))
    return dict(estimate=min(raw,.05 if g>.001 else 1.),raw=raw,weight=float(prob),guard=g)
