"""Rebuild the matched condition experiment; no current labels are used in training."""
from pathlib import Path
import sys,json,gzip,math,time,hashlib
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parents[2]/'results'
B=D/'p0_bridge_20261213'
Y=D/'direction_refit_20261213'
R=next(r for r in sorted(Y.glob('replay-*')) if (r/'forms.py').exists())
sys.path.insert(0,str(R))
import forms,panel as p,cases,infer,mixed
banks=['ACM','DBLP','Hetionet','IMDB','LastFM','MovieLens','PubMed']
def init():
    infer.setup()
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def dump(f,d):f.write_bytes(gzip.compress(json.dumps(d,separators=(',',':')).encode(),mtime=0))
def law(name):
    d=read(Y/'laws'/(name+'.json.gz'))['laws']['5']
    n=sum(d.values())
    return forms.cells({tuple(map(int,k.split(','))):v/n for k,v in d.items()})
def build(job):
    bank,b=job
    L=law(f'{bank}-{b}-ref_0')
    out=[];rows=[]
    for i in range(2):
        orig=f'{bank}-cp-{b}-{i}'
        tag=orig.replace('-cp-','-equal-')
        Q=law(f'{bank}-{b}-cp_{i}')
        common=sorted(L.keys()&Q.keys())
        masses=[(math.fsum(L[a].values()),math.fsum(Q[a].values())) for a in common]
        rho=math.fsum(min(x,y) for x,y in masses)
        obs=[];C=0.
        for a,(x,y) in zip(common,masses):
            m=min(x,y)/rho
            keys=sorted(L[a].keys()|Q[a].keys())
            ps,qs=[np.array([side[a].get(z,0.)/den for z in keys]) for side,den in [(L,x),(Q,y)]]
            C+=m*p.jsvec(ps,qs)
            if len(forms.u_law(a))>1:
                obs.append((a,m,m,[p.code(z) for z in keys],ps.cumsum(),qs.cumsum()))
        f=p.Allocation([z[:3] for z in obs])
        assert 0<C<=f.H+1e-12 and np.all(f.pi==.5)
        for j in range(9):
            pair,fr=cases.draw('guard-12131740-fh-'+orig,(f,obs),j)
            out.append((tag,5,j,pair,fr))
            z=mixed.single(pair,fr)
            rows.append(dict(tag=tag,bank=bank,block=b,trial=j,H=f.H,rho=rho,C=C,new=z['new'],raw=z['mix_raw'],half=z['half'],direct=z['direct'],pstar=z['pstar']))
    dump(B/'draws'/f'{bank}-{b}.json.gz',out)
    return rows
if __name__=='__main__':
    (B/'draws').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8,initializer=init) as pool:
        z=sum(pool.map(build,[(bank,b) for bank in banks for b in range(1,7)]),[])
    t=pd.DataFrame(z)
    assert len(t)==84*9
    t.to_csv(B/'matched_draws.csv',index=False)
    audit=pd.read_csv(Y/'review/paired_check.csv').query('scenario=="cp"').set_index('tag')
    np.testing.assert_allclose(t.C,audit.loc[t.tag.str.replace('-equal-','-cp-'),'matched_C'],atol=1.e-10)
    print(t.groupby('bank')[['rho','C','new','direct','half']].mean())
