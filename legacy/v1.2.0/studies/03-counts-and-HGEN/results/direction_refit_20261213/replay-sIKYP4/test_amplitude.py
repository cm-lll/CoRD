"""Independent enumerations of both the averaging and the extra exact test."""
from itertools import product,combinations
from math import log2,comb
import numpy as np
from scipy.special import comb as nck
if __package__:from . import wedge,amplitude
else:import wedge,amplitude

def direct(groups):
    vals=[]
    for n,pi,u,x,y,w in groups:
        v=[]
        for seq in product(range(len(u)), repeat=n):
            counts=np.bincount(seq,minlength=len(u))
            v.append((int(w@counts),np.prod(u[list(seq)]),counts))
        vals.append(v)
    return [(sum(t[0] for t in a),np.prod([t[1] for t in a]),[t[2] for t in a]) for a in product(*vals)]
def loss(p,q,pi):
    g=lambda a:-sum(z*log2(z) for z in a)
    p=(p+.5)/(p.sum()+len(p)*.5)
    q=(q+.5)/(q.sum()+len(q)*.5)
    return (g(pi*p+(1-pi)*q)-pi*g(p)-(1-pi)*g(q))/g([pi,1-pi])
def brute(groups):
    X=sum(x@w for n,p,u,x,y,w in groups)
    Y=sum(y@w for n,p,u,x,y,w in groups)
    ana=wedge.estimate(groups)[:,0]
    allx=direct(groups)
    obx=[g[3] for g in groups]
    for row in range(4):
        real=[r for r in allx if r[0]==X] if row<2 else [(X,1.,obx)]
        gen=allx if row%2 else [r for r in allx if r[0]==Y]
        result=norm=0.
        for (_,a,x),(_,b,y) in product(real,gen):
            norm+=a*b
            result+=a*b*sum(g[0]/48*loss(s,t,g[1]) for s,t,g in zip(x,y,groups))
        assert abs(ana[row]-result/norm)<1.e-13
    splits=[]
    for n,pi,u,x,y,w in groups:
        pooled=np.repeat(w,x+y)
        splits.append([sum(a) for a in combinations(pooled,n)])
    vals=[int(sum(t)>=X) for t in product(*splits)]
    assert abs(wedge.test(groups)-np.mean(vals))<1e-14
    for g in groups:g[-1][:]+=2
    np.testing.assert_allclose(wedge.estimate(groups)[:,0],ana,atol=1e-14,rtol=0)
def main():
    for v in ([1,0,1],[0,0,2],[2,0,0]):
        a=[(2,.3,np.array([.5,.25,.25]),np.array(v),np.array([0,1,1]),np.array([0,1,2])),
           (3,.55,np.array([.2,.8]),np.array([1,2]),np.array([3,0]),np.array([0,2]))]
        brute(a)
    g=[(48,.5,np.array([.5,.5]),np.array([0,48]),np.array([48,0]),np.array([0,1]))]
    assert wedge.test(g)==1/comb(96,48)
    h=wedge.estimate(g)[:,0]
    assert abs(h[0]-loss(g[0][3],g[0][4],.5))<1e-14
    assert abs(h[1]-h[3])<1e-14
    print("exact conditional average, shifts, split tails and 48+48 extreme verified")
if __name__=='__main__':main()
