"""Only the sampler sees conditional laws; allocation sees (A,r,s) and legal assignments."""
import json,math,hashlib,gzip,time,sys,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scipy.special import rel_entr
import pandas as pd
if __package__:
    from research_branches.graph_holdout_20261213.score import cells,u_law,hist,js,BANKS,load,D as PREV,OLD
    D=PREV.parent/'shape_allocation_20261213'
else:
    from score import cells,u_law,hist,js,BANKS,load
    D=Path(__file__).resolve().parent
    PREV=D/'parent'
    OLD=D/'old'
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def rngfor(tag,trial):return np.random.default_rng(int(hashlib.sha256(f'12139413-{tag}-{trial}'.encode()).hexdigest()[:16],16))
def code(k):return ','.join(map(str,k))
def jsvec(p,q):
    m=(p+q)*.5
    return float((rel_entr(p,m)+rel_entr(q,m)).sum()/(2*np.log(2)))
def weak(p,tag):
    rng=rngfor(tag,'weak')
    v={}
    for a,m in sorted(cells(p).items()):
        u=sorted(u_law(a))
        v[u[int(rng.integers(len(u)))]]=math.fsum(m.values())
    ks=sorted(p.keys()|v.keys())
    x,y=[np.array([z.get(k,0.) for k in ks]) for z in (p,v)]
    mx=jsvec(x,y)
    lo,hi=0.,1.
    if mx>.04:
        for _ in range(50):
            t=(lo+hi)/2
            if jsvec(x,(1-t)*x+t*y)>.04:hi=t
            else:lo=t
    q={k:s for k,s in zip(ks,(1-hi)*x+hi*y) if s>0}
    return q,mx
def rows(p,q,mode):
    left,right=cells(p),cells(q)
    out=[]
    C=B=0.
    for a in sorted(left.keys()|right.keys()):
        x,y=left.get(a,{}),right.get(a,{})
        r,s=math.fsum(x.values()),math.fsum(y.values())
        B+=js(r,s)
        if min(r,s)==0:continue
        ks=sorted(x.keys()|y.keys())
        X,Y=[np.array([m.get(k,0.)/t for k in ks]) for m,t in [(x,r),(y,s)]]
        if mode=='shapes':X=Y=(r*X+s*Y)/(r+s)
        C+=jsvec(r*X,s*Y)-js(r,s)
        if .5*(r+s)-js(r,s)<1e-13:continue
        u=u_law(a)
        if len(u)==1:continue
        assert all(k in u for k in ks)
        out.append((a,r,s,[code(k) for k in ks],X.cumsum(),Y.cumsum()))
    return out,max(C,0.),B
def risk(a,pi):
    # weighted JS(delta_k,U) = H(pi) - probability of k times binary posterior entropy at k
    h=-pi*math.log2(pi)-(1-pi)*math.log2(1-pi)
    value=0.
    for z in sorted(u_law(a).values()):
        w=(1-pi)*z
        value+=z*(1+(pi*math.log2(pi/(pi+w))+w*math.log2(w/(pi+w)))/h)
    return value
class Allocation:
    def __init__(self,frame):
        self.w=np.array([.5*(r+s)-js(r,s) for a,r,s in frame])
        self.H=float(self.w.sum())
        self.pi=np.array([r/(r+s) for a,r,s in frame])
        self.rating=[risk(a,p) for (a,r,s),p in zip(frame,self.pi)]
        self.order=np.array(sorted(range(len(frame)),key=lambda i:(self.rating[i],frame[i][0])),int)
    def designs(self,tag,trial):
        rng=rngfor(tag,trial)
        offset=rng.random()
        shuffle=rng.permutation(self.order.size)
        ret=[]
        for name,order,num in [('adaptive',self.order,6),('random6',shuffle,6),('old3',shuffle,3)]:
            c=(self.w[order]/self.H).cumsum();c[-1]=1.
            ids=order[np.searchsorted(c,(np.arange(num)+offset)/num,side='right')]
            ret.append((name,ids))
        return ret,rng.random((2,48))
def access(frame,obs,ids,unif):
    n=48//len(ids)
    pair=[[],[]]
    for z,i in enumerate(ids):
        _,_,_,keys,u,v=obs[i]
        for r,c in enumerate((u,v)):
            c[-1]=1.
            pair[r].extend(keys[k] for k in np.searchsorted(c,unif[r,z*n:(z+1)*n],side='right'))
    classes=[int(i) for i in ids]
    return pair,dict(H=frame.H,pi=frame.pi[ids].tolist(),group=classes)
def tasks(b,wait):
    if b in BANKS[:4]:
        with gzip.open(PREV/'other.json.gz','rt') as f:old=json.load(f)
        p=hist(OLD/b/'laws/ref_0.json')
        for a in old:
            if a['bank']==b:
                q={tuple(map(int,k.split(','))):x for k,x in a['q'].items()}
                yield b,a['source'],a['unit'],a['repeat'],p,q,None
    for mo in ('self','weak','perm','cp','shapes'):
        for j in range(1,5):
            p=hist(PREV/f'{b}_{j}/laws/ref_0.json')
            for i in range(4):
                mx=None
                if mo=='self':q=p
                elif mo=='weak':q,mx=weak(p,f'{b}-{mo}-{j}-{i}')
                else:
                    f=D/f'{b}_{j}/laws'/f'{"cp" if mo=="shapes" else mo}_{i}.json'
                    if wait:
                        for _ in range(1200):
                            if f.exists():break
                            time.sleep(2)
                    q=hist(f)
                yield b,mo,j,i,p,q,mx
def mainbank(b):
    dest=D/'sample'/b;dest.mkdir(exist_ok=True,parents=True)
    if __package__:
        for f in ['fit.json','queries.json','cp']:
            if not (dest/f).exists():(dest/f).symlink_to(OLD/b/f)
    meta=[];designs={};main={};fs={};omitted=[]
    for b,mode,j,i,p,q,mx in tasks(b,True):
        tag=f'{b}-{mode}-{j}-{i}'
        if not q or not p:
            omitted.append(tag);continue
        arr,C,B=rows(p,q,mode)
        if mode in ('self','shapes'):assert C<1e-9
        if mode=='weak':assert abs(C-min(.04,mx))<1e-10
        if mode in ('cp','perm'):
            f=D/f'{b}_{j}/laws/{mode}_{i}.json'
            z=load(f)
            assert max(abs(z['C']-C),abs(z['J']-C-B))<1e-10
        a=Allocation([r[:3] for r in arr])
        if not arr:
            assert C<1e-10
            designs[tag]={}
        else:
            sel,unif=a.designs(tag,0)
            d={name:access(a,arr,ids,unif) for name,ids in sel}
            designs[tag]=d
            main[tag],fs[tag]=d['adaptive']
        meta.append(dict(tag=tag,bank=b,mode=mode,fold=j,i=i,coarse=B,C=C,J=B+C,H=a.H,cells=len(arr),ceiling=mx,
                    draw_sha=digest(main.get(tag))))
    for name,d in [('inputs',main),('frame',fs),('cases',designs),('missing',omitted)]:
        (dest/(name+'.json')).write_text(json.dumps(d,separators=(',',':')))
    pd.DataFrame(meta).to_csv(dest/'audit.csv',index=False)
    (dest/'complete').write_text(str(len(main)))
    print(b,len(meta),len(main),len(omitted),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(7) as w:list(w.map(mainbank,BANKS))
