"""Decompose signed errors using exact distributions for audit only. Estimation never sees these outcomes."""
from pathlib import Path
import numpy as np,pandas as pd
import itertools,sys,json
from concurrent.futures import ProcessPoolExecutor
import validate as v, pilot,shared,proposal,cases
import estimator
p=cases.p
D=Path(__file__).resolve().parent
orig=cases.D
def div(x,y,pi):
    return float(proposal.gap(x,y,pi).sum())
def observed(pair,f):
    stats,w=shared.m.inputs(pair,f)
    _,est=shared.calc(stats,w,shared.prior(f),detail=True)
    for i,(g,it) in enumerate(itertools.groupby(pilot.cells(pair,f),key=lambda row:row[0])):
        cells=list(it)
        n,pi=cells[0][2:4]
        assert n==w[i]*48
        u,x,y=np.asarray([z[4:] for z in cells]).T
        k=len(u)
        direct=div(x/n,y/n,pi)
        half=div((x+.5)/(n+k*.5),(y+.5)/(n+k*.5),pi)
        assert abs(half)<=direct+1e-9
        yield g,[p.code(z[1]) for z in cells],dict(n=n,pi=pi,k=k,u=','.join(map(str,u)),x=','.join(map(str,x.astype(int))),y=','.join(map(str,y.astype(int))),
            shared=est[i],direct=direct,half=half,mass=w[i]*f['H'],both=((x>0)&(y>0)).sum(),
            unique=((x+y)>0).sum(),peak=max(x.max(),y.max())/n,majx=x.max()/n,majy=y.max()/n,
            overlap=np.minimum(x,y).sum()/n,skew=abs(2*pi-1),z=np.sqrt(np.mean((2*np.asarray(f['pi'])-1.)**2)))
def truth(design):
    alloc,obs=design
    out=[]
    for idx,(key,r,s,keys,u,vv) in enumerate(obs):
        x,y=np.diff(np.r_[0,u]),np.diff(np.r_[0,vv])
        assert min(x.min(),y.min())>-1e-12
        x,y=x.clip(min=0),y.clip(min=0)
        ds=div(x,y,alloc.pi[idx])
        if not np.isfinite(ds):raise ValueError(ds)
        out.append((str(key),ds,dict(zip(keys,x)),dict(zip(keys,y))))
    return out
def worker(job):
    b,h,phase=job
    old=phase=='dev'
    if not old:
        from sample import setup
        setup()
    rr=[];bb=[]
    for tag,mode,block,C,J,design in v.tasks(b,h):
        alloc,obs=design
        if not obs:
            assert C<1e-10
            raise ValueError('empty group '+tag)
        real=truth(design)
        assert abs(np.dot(alloc.w,[i[1] for i in real])-C)<1e-9
        for j in range(9):
            A=''+tag if old or h else 'fh-'+tag
            pair,f=cases.draw(A,design,j)
            guard=estimator.read(pair,f,True,True)['poly_p']
            meta=dict(tag=tag,bank=b,mode=mode,block=block,trial=j)
            row=dict(**meta,C=C,J=J,H=f['H'],guard=guard,sha=p.digest(pair))
            start=len(rr)
            for g,keys,read in observed(pair,f):
                shape,ds,px,qx=real[g]
                rr.append(dict(**meta,**read,g=g,shape=shape,actual=ds,natural=alloc.w[g],
                     keys=';'.join(keys),p=','.join(str(px.get(k,0.)) for k in keys),q=','.join(str(qx.get(k,0.)) for k in keys)))
            for col in ('shared','half','direct','actual'):
                row[col]=sum(r['mass']*r[col] for r in rr[start:])
            row['base']=min(row['shared'],.05 if guard>.001 else 1.)
            bb.append(row)
    print(phase,b,h,len(bb),flush=True)
    return bb,rr
def run(phase,only=False):
    jobs=[(b,True,phase) for b in v.hg.BANKS]+([] if only else [(b,False,phase) for b in cases.BANKS])
    with ProcessPoolExecutor(len(jobs)) as pool:
        parts=list(pool.map(worker,jobs))
    batches=pd.DataFrame([r for batch,_ in parts for r in batch])
    rows=pd.DataFrame([r for _,rr in parts for r in rr])
    if phase=='dev':
        last=pd.read_csv(orig/'final/predictions.csv.gz')
        compare=batches.merge(last,on=['tag','trial'],validate='one_to_one')
        assert len(compare)==len(batches)
        for k,l in [('C_x','C_y'),('base','shared_y'),('guard','poly_p'),('direct_x','same_prior')]:
            np.testing.assert_allclose(compare[k],compare[l],rtol=0,atol=1e-9)
        fixed=batches[batches.trial==0].merge(pd.read_csv(orig/'checks/fixed.csv'),on='tag',validate='one_to_one')
        np.testing.assert_allclose(fixed.half_x,fixed.half_y,rtol=0,atol=1e-10)
    path=D/('audit' if only else phase);path.mkdir(exist_ok=True)
    for name,a in [('groups',rows),('batches',batches)]:
        a.to_csv(path/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=1))
    print('paired',len(batches),len(rows),flush=True)
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
