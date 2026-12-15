"""Check targets and estimates using anonymized count tables. Python >=3.9."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,math,sys,gzip,os
import numpy as np
import forms
from functools import lru_cache
home=Path(__file__).resolve().parent
D=home if (home/'hist').exists() else home.parents[1]/'results'/home.name
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
@lru_cache(8)
def hist(key):return read(D/'hist'/(key+'.gz'))
def flat(c):return {tuple(map(int,k.split(','))):v for k,v in c.items()}
def law(d):
    t=sum(d.values())
    return {k:v/t for k,v in d.items()}
def value(p,q):
    return math.fsum(.5*(x*math.log2(2*x/(x+y)) if x else 0)+.5*(y*math.log2(2*y/(x+y)) if y else 0) for x,y in zip(p,q))
def js(p,q):
    k=sorted(p.keys()|q.keys())
    return value([p.get(i,0.) for i in k],[q.get(i,0.) for i in k])
def compute(a,b,smooth=False):
    # Sum the conditional contributions indirectly as joint JS minus group JS.
    x,y=map(forms.cells,(a,b))
    g,h=map(lambda v:law({i:sum(q.values()) for i,q in v.items()}),(x,y))
    rho=sum(min(g[i],h[i]) for i in sorted(g.keys()&h.keys()))
    u,v=map(law,(a,b));eq=0.
    for i in sorted(g.keys()&h.keys()):
        keys=set(x[i])|set(y[i])
        if smooth:
            ks=set(forms.u_law(i));assert keys<=ks
            keys=ks
        t=.5 if smooth else 0.
        p=law({k:x[i].get(k,0)+t for k in keys});q=law({k:y[i].get(k,0)+t for k in keys})
        for k in keys:u[k]=g[i]*p[k];v[k]=h[i]*q[k]
        eq+=js(p,q)*min(g[i],h[i])
    j=js(u,v);b=js(g,h)
    return j,b,j-b,eq/rho,rho
def chk(x,y):
    err=max(abs(i-j) for i,j in zip(x,y))
    assert err<1e-10,(x,y,err)
    return err
def check_frame(x,y,s):
    assert sum(x.values())==sum(y.values())==24576
    v=compute(x,y);w=compute(x,y,True)
    return chk((v[2],v[3],v[4],w[2],w[3]),[s[k] for k in ['cp','equal','rho','cp_half','equal_half']])
def check(f):
    d=read(f)
    if isinstance(d,list):
        h=hist(f.name.split('.')[0])
        return max(check_frame(*map(flat,p),s) for p,s in zip(h,d))
    m=d['meta'];k=m['id'];a=flat(hist('%s-%s-ref_0'%(m['bank'],m['block'])))
    h=hist(k);b=flat(h[0])
    assert (sum(a.values()),sum(b.values()))==(d['ref_sets'],d['gen_sets'])
    vals=compute(a,b)
    err=chk(vals,[d['truth'][j] for j in ['joint','between','obs','matched','rho']])
    pooled=forms.cells(Counter(law(a))+Counter(law(b)))
    for r,z in zip(d['rows'],h[1:]):
        x,y=map(flat,z)
        err=max(err,check_frame(x,y,r['frame']))
        seed=int(hashlib.sha256(('mixed-control'+str((k,r['trial']))).encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(seed)
        def simulate(side):
            c={}
            for group,u in forms.cells(side).items():
                v=pooled[group];p=np.asarray(list(v.values()))
                for j,n in zip(v,rng.multinomial(sum(u.values()),p/p.sum())):
                    if n:c[j]=int(n)
            return c
        err=max(err,check_frame(simulate(x),simulate(y),r['control']))
    return err
if __name__=='__main__':
    files=sorted((D/'runs').glob('*.gz'))+sorted((D/'controls').glob('*.gz'))
    assert len(files)==462
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','4'))) as p:
        r=list(p.map(check,files))
    print('PASS: 420 exact targets, 1260 retained pairs of samples 1260 frequency-only controls and 126 same-network pairs.',max(r))
