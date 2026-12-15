"""Frozen two-test guard. Only conditional observations enter the two tests."""
import numpy as np
from collections import Counter
from scipy.special import gammaln
if __package__:
    from research_branches.scale_transfer_20261213 import infer,forms
else:import infer,forms
T=.05
ALPHA=.001
B=9999
SEED=12131872
LG=gammaln(.5+np.arange(97))-gammaln(.5)

def directional(pair,frame):
    arr=np.asarray(pair)
    ids=np.repeat(frame['group'],8)
    assert arr.shape==(2,48) and len(ids)==48
    rng=np.random.default_rng(SEED)
    stats=np.zeros(B+1)
    for i in np.unique(ids):
        xc,yc=(Counter(infer.estimator.parse(k) for k in row[ids==i]) for row in arr)
        support=sorted(xc.keys()|yc.keys())
        h=forms.form(support[0])
        assert all(forms.form(a)==h for a in support)
        u=forms.u_law(h)
        x,y=np.array([[z[k] for k in support] for z in [xc,yc]])
        assert x.sum()==y.sum()
        if len(x)==1:continue
        total=x+y
        # Under equality in this group every split of n out of 2n is exchangeable.
        # This vector samples all such labelings with their hypergeometric weights.
        r=np.empty((B+1,len(x)),dtype=np.int64);r[0]=x
        r[1:]=rng.multivariate_hypergeometric(total,int(x.sum()),size=B,method='marginals')
        # log J(r) + log U(total-r), dropping constants given the pool
        stats+=LG[r].sum(axis=1)+(total-r)@np.log([u[k] for k in support])
    return np.mean(stats>=stats[0]-1e-9)

def combine(z,p):
    a=z['raw_hybrid'];h=z['half'];w=z['mix']
    q=z['guard']
    passed=min(q,p)<=ALPHA/2
    lower=min(a,T)
    # The chance component can release only the excess supported by both readings.
    shared=max(0.,min(a,h)-T)
    excess=(1.-w)*max(0.,a-T)+w*shared
    outcome=lower+excess if passed else lower
    if a<=T:assert outcome==a
    assert -1e-10<=outcome<=a+1e-10
    return dict(new=outcome,p_dir=p,dual=a if passed else lower,
               dir_only=a if p<=ALPHA else lower,half_dual=h if passed else min(h,T),
               general=a if q<=ALPHA/2 else lower,
               agree_old=lower+excess if q<=ALPHA else lower)

def estimate(pair,frame):
    z=infer.predict(pair,frame)
    p=directional(pair,frame) if max(z['raw_hybrid'],z['half'])>T else 1.
    # p=1 is a short-circuit sentinel only. Do not use it to summarize significance.
    return dict(**z,**combine(z,p),tested=max(z['raw_hybrid'],z['half'])>T)
