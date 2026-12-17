"""Exact conditional label-split distribution of two specified discrete statistics."""
from math import comb,lgamma,log,prod
from collections import Counter
from functools import lru_cache
import numpy as np
if __package__:
    from . import scoring
else:import scoring
# Each cell contributes an integer score, in units of 1/32 nat.
# For a fixed split size n, subtracting log(n) times the number allocated to X
# changes only the offset (before rounding). Counts use disjoint 96-bit slots.
STEP=32
WIDTH=96
L=[lgamma(.5+i)-lgamma(.5) for i in range(97)]
@lru_cache(80000)
def part(rows,directional):
    n=sum(q[0] for q in rows)//2
    assert 1<=n<=48 and sum(q[1] for q in rows)==n
    if len(rows)==1:return 1,1,0
    state={0:1}
    remain=n*2
    cutoff=0
    for m,actual,u in rows:
        remain-=m
        score=[round(STEP*(L[a]-a*log(n*u) if directional else L[a]+L[m-a])) for a in range(m+1)]
        mn=min(score)
        cutoff+=score[actual]-mn
        shifts=[WIDTH*(s-mn) for s in score]
        coeff=[comb(m,j) for j in range(m+1)]
        nxt={}
        for p,v in state.items():
            for a in range(max(0,n-p-remain),min(m,n-p)+1):
                nxt[p+a]=nxt.get(p+a,0)+((v*coeff[a])<<shifts[a])
        state=nxt
    return state[n],comb(2*n,n),cutoff
def tail(cells,direction):
    hist,total,x=1,1,0
    for r in cells:
        h,d,k=part(r,direction)
        hist*=h;total*=d;x+=k
    # Folding coefficients modulo 2**WIDTH-1 is a lossless sum since total < 2**96-1.
    mask=(1<<WIDTH)-1
    assert total<mask and hist%mask==total
    num=(hist>>(x*WIDTH))%mask
    assert 1<=num<=total
    return num/total
def tests(pair,fr):
    ids=np.repeat(fr['group'],8)
    assert len(ids)==48
    cells=[]
    for j in np.unique(ids):
        a,b=(Counter(scoring.infer.estimator.parse(k) for k in np.asarray(row)[ids==j]) for row in pair)
        support=sorted(a.keys()|b.keys())
        h=scoring.forms.form(support[0])
        assert all(scoring.forms.form(k)==h for k in support)
        u=scoring.forms.u_law(h)
        cells.append(tuple(sorted((a[k]+b[k],a[k],u[k]) for k in support)))
    return tail(cells,False),tail(cells,True)

FAMILY=554*4
CUT=.05/(2*FAMILY)
def estimate(pair,fr):
    z=scoring.estimate(pair,fr)
    z['initial']=z.pop('new')
    a,h,w=z['raw_hybrid'],z['half'],z['mix']
    p,q=tests(pair,fr) if z['tested'] else (1.,1.)
    def read(cut):
        t=min(a,.05)
        if min(p,q)>cut:return t
        return t+(1-w)*max(0.,a-.05)+w*max(0.,min(a,h)-.05)
    ok=min(p,q)<=CUT
    z.update(new=read(CUT),strict=read(CUT/9),local=read(.0005),
        half_exact=h if ok else min(h,.05),unshrunk=a if ok else min(a,.05),
        symmetric=read(CUT) if p<=CUT else min(a,.05),ptest=p,ptestdir=q)
    assert 0<=z['strict']<=z['new']<=z['local']+1.e-12
    return z
