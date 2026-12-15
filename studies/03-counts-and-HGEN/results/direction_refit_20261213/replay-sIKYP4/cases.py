"""Design and evaluation data kept apart. Uses the old assignment, unchanged."""
from pathlib import Path
import pandas as pd,numpy as np, json,sys
from concurrent.futures import ProcessPoolExecutor
if __package__:
    from research_branches.shape_allocation_20261213 import panel as p
    from research_branches.pooled_contrast_20261213.sources import BANKS,FOLDS
    D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
    N=2
else:
    import panel as p
    D=p.D;BANKS=p.BANKS;FOLDS=range(1,7);N=2

def key(b,t,j,i):return f'{b}-{t}-{j}-{i}'
def tilt(P,tag):
    # Preserve all support probabilities strictly positive and the shape margins fixed.
    rng=p.rngfor(tag,'tilt')
    keys=sorted(P)
    x=np.asarray([P[a] for a in keys])
    by_shape=p.cells(P)
    S={k:i for i,s in enumerate(sorted(by_shape)) for k in by_shape[s]}
    ix=np.asarray([S[a] for a in keys])
    signs=rng.uniform(-1.,1.,len(x))
    r=np.bincount(ix,weights=x)
    def q(beta):
        y=x*np.exp(beta*signs)
        return y*(r/np.bincount(ix,weights=y))[ix]
    mx=p.jsvec(x,q(32.))
    l,h=0.,32.
    if mx>.04:
        for _ in range(46):
            mid=(l+h)/2
            if p.jsvec(x,q(mid))<.04:l=mid
            else:h=mid
    out=dict(zip(keys,q(h).tolist()))
    assert np.all(np.array(list(out.values()))>0)
    return out,mx
def designs(b):
    for j in FOLDS:
        loc=D/f'{b}_{j}'/'laws'
        P=p.hist(loc/'ref_0.json')
        for i in range(N):
            gen=p.hist(loc/f'cp_{i}.json')
            for mode in ('cp','perm','weak','tilt','self','shapes'):
                tag=key(b,mode,j,i)
                cap=None
                if mode=='self':Q=P
                if mode in ('cp','shapes'):Q=gen
                if mode=='weak':Q,cap=p.weak(P,'pref-confirm-'+tag)
                if mode=='tilt':Q,cap=tilt(P,'pref-confirm-'+tag)
                if mode=='perm':Q=p.hist(loc/f'perm_{i}.json')
                if not P or not Q:yield tag,{},None;continue
                obs,C,B=p.rows(P,Q,mode)
                if cap is not None:assert abs(C-min(cap,.04))<1e-9 and abs(B)<1e-10
                if mode in ('self','shapes'):assert C<1e-10
                if mode in ('cp','perm'):
                    known=p.load(loc/f'{mode}_{i}.json')
                    assert abs(C-known['C'])<1e-10 and abs(C+B-known['J'])<1e-10
                alloc=p.Allocation([x[:3] for x in obs])
                if not obs:assert abs(C)<1e-10
                if cap is not None and cap<.04-1.e-10:mode+='_short'
                row=dict(tag=tag,mode=mode,bank=b,fold=j,i=i,cohort='new_training',
                         C=C,coarse=B,J=C+B,H=alloc.H,cap=cap)
                yield tag,row,(alloc,obs)
def draw(tag,stuff,r):
    alloc,obs=stuff
    if not obs:return None
    sel,unif=alloc.designs('pref-confirm-'+tag,r)
    return p.access(alloc,obs,dict(sel)['adaptive'],unif)
def build(b):
    folder=D/'sample'/b;folder.mkdir(parents=True,exist_ok=True)
    for name in ('cp','fit.json','queries.json'):
        if not (folder/name).exists():(folder/name).symlink_to(p.OLD/b/name)
    data={};frame={};rows=[];missing=[]
    for tag,row,stuff in designs(b):
        if stuff is None:
            missing.append(tag);continue
        z=draw(tag,stuff,0)
        if z:data[tag],frame[tag]=z
        row['draw_sha']=p.digest(data.get(tag));rows.append(row)
    assert len(rows)+len(missing)==72
    for k,v in [('inputs',data),('frame',frame),('missing',missing)]:
        (folder/(k+'.json')).write_text(json.dumps(v))
    pd.DataFrame(rows).to_csv(folder/'audit.csv',index=False)
    (folder/'complete').write_text(str(len(data)))
    print(b,len(data),len(rows),len(missing),flush=True)
if __name__=='__main__':
    assert __package__
    with ProcessPoolExecutor(7) as w:list(w.map(build,BANKS))
