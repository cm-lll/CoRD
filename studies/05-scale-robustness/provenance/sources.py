"""Seven inputs used before neighborhood extraction. No new data download."""
import os,sys,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
banks=['IMDB','PubMed','ACM','DBLP','MovieLens','LastFM','Hetionet']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(root,name,t,e):
    e=np.asarray(e);e[:,:2].sort(axis=1)
    assert np.all(e[:,0]<e[:,1]) and len(np.unique(e[:,0]*np.int64(len(t))+e[:,1]))==len(e)
    file=root/(name+'.txt')
    with file.open('w') as f:
        print(len(t),len(e),file=f);print(*t,file=f)
        np.savetxt(f,e,fmt='%d')
    return dict(n=len(t),m=len(e),layers=len(set(e[:,2])),maxdeg=int(np.bincount(e[:,:2].ravel()).max()),sha=sha(file))
def ring(root,n):
    # A,B,director,actor,genre,connector.
    assert n%4==0
    t=np.tile([0,0,1,2,3,4],n)
    for mode in ['ref','bcm']:
        e=[]
        for k in range(n):
            i=6*k;shift=int((k%4==3) if mode=='ref' else (k%4!=3))
            e.extend([(i,i+4,1),(i+1,i+4,1),(i,i+2,2),(i+shift,i+3,3),(i+4,i+5,4),(i+5,(i+6)%(n*6)+4,4)])
        print('cycle',n,mode,write(root,'cycle'+str(n)+'-'+mode,t,e),flush=True)
def probs(du,dv,same):
    # Repeated parameter for all vertices with a given degree within an endpoint type.
    # Scale coordinates by sqrt multiplicity for a comparable convergence test.
    a,iu,x=np.unique(du,return_inverse=True,return_counts=True)
    b,iv,y=np.unique(dv,return_inverse=True,return_counts=True)
    k=len(a)
    w=np.outer(x.astype(float),y)
    if same:w[np.diag_indices(k)]-=x
    size=x if same else np.r_[x,y]
    tot=size*(a if same else np.r_[a,b])
    def logits(h):return h[:k,None]+(h if same else h[k:])
    def fn(s):
        h=s/np.sqrt(size)
        l=logits(h)
        m=expit(l)*w
        grad=(m.sum(axis=1) if same else np.r_[m.sum(axis=1),m.sum(axis=0)])-tot
        value=(np.logaddexp(0,l)*w).sum()/(2 if same else 1)-tot@h+.00005*(size@h**2)
        return value,(grad+.0001*size*h)/np.sqrt(size)
    a0=np.log((tot/size+.0001)/np.sqrt(max(1,du.sum())))
    fit=minimize(fn,np.sqrt(size)*a0,jac=True,method='L-BFGS-B',options=dict(maxiter=2500,ftol=1e-15,gtol=1e-8,maxls=60))
    # Finish the same convex fit by damped Newton when L-BFGS stalls on hubs.
    from scipy.linalg import solve
    h=fit.x/np.sqrt(size)
    for itr in range(45):
        prob=expit(logits(h))
        agg=prob*w; second=agg*(1.-prob)
        row=agg.sum(1) if same else np.r_[agg.sum(1),agg.sum(0)]
        grad=row-tot+.0001*size*h
        if np.max(np.abs(grad/size))<1e-7:break
        H=np.diag((second.sum(1) if same else np.r_[second.sum(1),second.sum(0)])+.0001*size)
        if same:H+=second
        else:H[:k,k:]=second;H[k:,:k]=second.T
        step=solve(H,grad,assume_a='pos',check_finite=False)
        h-=step/max(1.,float(np.max(np.abs(step)))/2.)
    assert np.max(np.abs(grad/size))<1e-7
    mat=prob*w
    delta=(mat.sum(axis=1) if same else np.r_[mat.sum(axis=1),mat.sum(axis=0)])-tot
    return prob,iu,iv,dict(ok=bool(max(abs(grad/size))<1e-7),newton=itr,bfgs=int(fit.nit),maxerr=float(max(abs(delta/size))),grad=float(max(abs(grad/size))))
def draw(t,edges,bank):
    rng=np.random.default_rng(888010+banks.index(bank))
    rr=np.random.default_rng(999010+banks.index(bank))
    out=[];sw=[];stats=[]
    for r in sorted(np.unique(edges[:,2])):
        z=edges[edges[:,2]==r,:2]
        types=np.unique(np.sort(t[z],axis=1),axis=0)
        assert len(types)==1
        a,b=types[0];u,v=np.flatnonzero(t==a),np.flatnonzero(t==b)
        perm=np.arange(len(t));perm[u]=rr.permutation(u)
        if a!=b:perm[v]=rr.permutation(v)
        sw.append(np.c_[perm[z],np.full(len(z),r)])
        deg=np.bincount(z.ravel(),minlength=len(t))
        p,ix,iy,info=probs(deg[u],deg[v],a==b)
        stats.append(dict(relation=int(r),**info))
        step=max(1,1000000//len(v))
        for i in range(0,len(u),step):
            pp=p[ix[i:i+step,None],iy]
            yes=rng.random(pp.shape)<pp
            if a==b:yes&=np.arange(i,i+len(yes))[:,None]<np.arange(len(v))
            x,y=np.where(yes)
            out.append(np.c_[u[x+i],v[y],np.full(len(x),r)])
    return np.vstack(out),np.vstack(sw),stats
def real(b):
    from research_branches.graph_holdout_20261213 import cohort as c
    t,s,adj,prior,hashes,ind=c.data(b)
    assert hashes==c.load(c.D/(b+'.json'))['hashes']
    assert len(set(map(tuple,s)))==len(s)
    labels={tuple(x):i+1 for i,x in enumerate(s)}
    edges=np.array([(i,j,labels[tuple(sorted((t[i],t[j])))]) for i,a in enumerate(adj) for j in sorted(a) if j>i],dtype=np.int64)
    gen,sw,stats=draw(t,edges,b)
    z=dict(bank=b,inputs=hashes,fit=stats)
    for key,es in [('ref',edges),('perm',sw),('bcm',gen)]:
        z[key]=write(D/'graphs',b+'-'+key,t,es)
    (D/'graphs'/(b+'.json')).write_text(json.dumps(z,indent=1))
    print(b,len(t),len(edges),len(gen),max(x['maxerr'] for x in stats),flush=True)
if __name__=='__main__':
    for n in (32,64,320,3200,32000):ring(D/'graphs',n)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as p:list(p.map(real,banks))

