"""Independent brute-force tests on small groups with opposing signs."""
import numpy as np
from itertools import combinations,product
from scipy.special import logsumexp
if __package__:from . import contrast,odds,mixed
else:import contrast,odds,mixed
def main():
    u=np.array([.3,.4,.3])
    g=[(2,.4,u,np.array([0,0,2]),np.array([1,1,0]),np.arange(3)),
       (3,.6,u,np.array([2,1,0]),np.array([0,1,2]),np.arange(3))]
    a,_=contrast.signals(g)
    stats=[];real=0
    el,js,mass=odds.kernel(g)
    for i,(n,pi,u,x,y,w) in enumerate(g):
        vec=np.repeat(w,x+y)
        d=np.array([2*vec[list(z)].sum()-vec.sum() for z in combinations(range(2*n),n)])
        stats.append([contrast.rank(v) for v in d])
        real+=contrast.rank(int(w@(x-y)))
        t=odds.B[:,None]*d[None,:]/2
        for j,r in enumerate([1,-1]):
            ref=r*odds.B*(w@(x-y))/2-logsumexp(t*r,axis=1)+np.log(len(d))
            np.testing.assert_allclose(ref,el[i,j],atol=1e-12)
    np.testing.assert_allclose(a['undirected'],np.mean([sum(v)>=real for v in product(*stats)]))
    # Explicit enumeration of latent absolute slopes and directions.
    m=len(odds.B)-1
    private=np.full((m,m),.25/m)+.75*np.eye(m)
    joint=private.T@private/m
    lf=np.exp(el[:,:,1:])
    L=lf.mean(axis=1)
    R=(lf*js[:,:,1:]).mean(axis=1)
    val=(mass[0]*R[0]@joint@L[1]+mass[1]*L[0]@joint@R[1])/(L[0]@joint@L[1])
    np.testing.assert_allclose(odds.aggregate((el,js,mass),share=.75)[0],val,atol=1e-12)
    rev=[(n,1-pi,u,y,x,w) for n,pi,u,x,y,w in g]
    b,_=contrast.signals(rev)
    assert a['undirected']==b['undirected'] and a['spread']==b['spread']
    np.testing.assert_allclose(odds.aggregate(odds.kernel(rev),share=.75)[0],val,atol=1e-12)
    np.testing.assert_allclose(mixed.protect([.01,.051,.2],[False,False,True]),[.01,.05,.2])
    print('split tails, opposite slopes, marginalized JS, pooled variance and cap verified')
if __name__=='__main__':main()
