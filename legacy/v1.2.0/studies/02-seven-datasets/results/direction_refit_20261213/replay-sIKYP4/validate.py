"""Fixed comparison. All predictions depend only on conditional draws and historical rates."""
from pathlib import Path
import sys,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
if __package__:from . import cases,verify as v,hgen_eval as hg,weighted,rates,evidence as ev
else:import cases,verify as v,hgen_eval as hg,weighted,rates,evidence as ev
D=cases.D
p=cases.p
fast=['rate','shared','candidate','poly','new','same_prior','direct','raw_rate','no_pool','full_pool']
extras=['conditional','outside','pgd','rebase','counts']
def infer(pair,f,bank,full):
    old=v.compute((pair,f),False,bank)
    w,l,g,m2=rates.details(pair,f)
    base=np.column_stack([w,l,g,np.ones_like(l)])
    def pred(t,pool=.9,adj=0.):
        # Joint likelihood does not need the pooled totals.
        w=t[:,0];ll=t[:,1:6];z=t[:,6:11]
        rms=np.mean((2*np.array(f['pi'])-1.)**2)**.5
        b=(1-rms)*np.ones(5)/5+rms*np.array([.25,.5,.25,0.,0.])
        b[1:]*=.75/b[1:].sum()
        b[0]=.25
        def mix(u):return pool*u+(1.-pool)*(u@b)[:,None]
        d=mix(ll)
        post=rates.softmax(np.log(b.clip(1.e-100))+np.log(d).sum(0))
        return float(w@(mix(z)/d)@post*f['H'])
    cap=.05 if old['poly_p']>.001 else 1.
    raw=pred(base)
    y={k:old[k] for k in ['shared','candidate','poly','new','poly_p']}
    y.update(same_prior=weighted.empirical(pair,f,True),direct=weighted.empirical(pair,f,False),
             raw_rate=raw,rate=min(raw,cap),no_pool=min(pred(base,0.),cap),full_pool=min(pred(base,1.),cap))
    if full:
        extra=ev.obtain(pair,f)
        assert abs(raw-f['H']*ev.estimate(extra,f,.9,.25,0.))<1.e-10
        y['conditional']=min(f['H']*ev.estimate(extra,f,.9,.25,1.),cap)
        w,l,g,_=rates.details(pair,f,bank)
        y['outside']=min(pred(np.column_stack([w,l,g])),cap)
    assert 0.<=raw<=f['H']+1e-10
    return y

def tasks(bank,h):
    if not h:
        for tag,row,data in cases.designs(bank):
            assert data is not None and data[1]
            yield tag,row['mode'],row['fold'],row['C'],row['J'],data
        return
    folder=hg.D/'sample'/bank
    P=p.hist(folder/'ref.json')
    for obj in p.load(folder/'requests.json'):
        if not obj['included']:continue
        tag=obj['tag']
        obs,C,B=p.rows(P,p.hist(folder/(tag+'.json')),'hgen')
        yield tag,'hgen',obj['train'],C,B+C,(p.Allocation([t[:3] for t in obs]),obs)

def rescale(data,alpha):
    alloc,obs=data
    changed=[];target=0.
    for i,(a,r,s,keys,x,y) in enumerate(obs):
        pi=alloc.pi[i]
        mid=pi*x+(1.-pi)*y
        xx=alpha*x+(1-alpha)*mid
        yy=alpha*y+(1-alpha)*mid
        assert np.max(abs(mid-pi*xx-(1-pi)*yy))<1e-10
        px,py=[np.diff(np.r_[0.,w]).clip(0.) for w in (xx,yy)]
        target+=alloc.w[i]*rates.proposal.gap(px,py,pi).sum()
        changed.append((a,r,s,keys,xx,yy))
    return max(0.,target),(alloc,changed)

def run(arg):
    b,h=arg
    rows=[];paths=[]
    s=(hg.D if h else D)/'sample'/b
    inputs,frames=[p.load(s/(name+'.json')) for name in ('inputs','frame')]
    v.measure.A=s.parent
    baselines=v.measure.other(b).set_index('tag').to_dict(orient='index')
    for tag,mode,fold,C,J,data in tasks(b,h):
        for i in range(9):
            pair,f=cases.draw(tag,data,i)
            y=infer(pair,f,b,not i)
            if not i:
                assert inputs[tag]==pair and frames[tag]==f and baselines[tag]['draw_sha']==p.digest(pair)
                assert abs(baselines[tag]['direct']-y['direct'])<1e-9
                y.update(baselines[tag])
            rows.append(dict(tag=tag,mode=mode,bank=b,fold=fold,trial=i,C=C,J=J,H=f['H'],**y))
            if mode=='cp' and not i:
                last=-1.
                for alpha in [0.,.25,.5,.75,1.]:
                    truth,draw=rescale(data,alpha)
                    assert truth>=last-1.e-10
                    last=truth
                    pair2,f2=cases.draw(tag,draw,0)
                    assert f==f2
                    y2=infer(pair2,f2,b,False)
                    if alpha==1:
                        assert pair==pair2 and abs(C-truth)<1e-10 and abs(y2['rate']-y['rate'])<1e-10
                    if alpha==0:assert truth<1e-10
                    paths.append(dict(tag=tag,bank=b,fold=fold,alpha=alpha,C=truth,**y2))
    assert set(baselines)==set(inputs)==set(z['tag'] for z in rows)
    print(b,h,len(rows),len(paths),flush=True)
    return rows,paths

def generate(out):
    out.mkdir(exist_ok=True,parents=True)
    args=[(b,False) for b in cases.BANKS]+[(b,True) for b in hg.BANKS]
    with ProcessPoolExecutor(9) as pool:result=list(pool.map(run,args))
    t,x=[pd.DataFrame([r for pair in result for r in pair[i]]) for i in range(2)]
    assert len(x)==420 and len(t)==(504+36)*9
    t.to_csv(out/'predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=1))
    x.to_csv(out/'strength.csv',index=False)
    summaries(t,x,out)

def summaries(t,x,out):
    acc=[];limits=[];effects=[]
    for panel,sel,methods in [('fixed',t.trial==0,fast+extras),('repeat',t.trial>0,fast)]:
        d=t[sel].copy()
        assert d[methods].notna().all().all()
        for label in ['weak','tilt']:
            h=d[d['mode'].isin([label,label+'_short'])].copy()
            h['mode']=label+'_all';d=pd.concat([d,h])
        for mode,g in d.groupby('mode'):
            for m in methods:
                z=g.assign(error=abs(g[m]-g.C),base=abs(g.shared-g.C))
                index=z.groupby(['bank','fold'])[['C',m,'base','error']].mean()
                for (b,i),row in index.iterrows():
                    acc.append(dict(panel=panel,mode=mode,bank=b,block=i,method=m,truth=row.C,estimate=row[m],mae=row.error,gain=row.base-row.error))
                limits.append(dict(panel=panel,mode=mode,method=m,n=len(g),above01=(g[m]>.01+1e-10).sum(),above05=(g[m]>.05+1e-10).sum(),peak=g[m].max()))
    pd.DataFrame(limits).to_csv(out/'limits.csv',index=False)
    z=pd.DataFrame(acc)
    z.to_csv(out/'blocks.csv',index=False)
    cols=['truth','estimate','mae','gain']
    b=z.groupby(['panel','mode','method','bank'])[cols].mean().reset_index()
    b.to_csv(out/'banks.csv',index=False)
    b.groupby(['panel','mode','method'])[cols].mean().to_csv(out/'overall.csv')
    for (panel,mode),u in b.groupby(['panel','mode']):
        wide=u.pivot(index='bank',columns='method',values='mae')
        for m in wide:
            delta=wide[m]-wide.rate
            effects.append(dict(panel=panel,mode=mode,against=m,win=(delta>1.e-10).sum(),tie=(delta.abs()<=1.e-10).sum(),loss=(delta< -1.e-10).sum(),gain=delta.mean(),min_without_one=(delta.sum()-delta.max())/(len(delta)-1) if len(delta)>1 else None))
    pd.DataFrame(effects).to_csv(out/'differences.csv',index=False)
    rr=[]
    for m in fast:
        for alpha,g in x.groupby('alpha'):
            rr.append(dict(method=m,alpha=alpha,truth=g.C.mean(),estimate=g[m].mean(),mae=abs(g[m]-g.C).mean()))
    pd.DataFrame(rr).to_csv(out/'path.csv',index=False)
if __name__=='__main__':
    if __package__:generate(D/'final')
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);generate(out)
            assert set(i.name for i in out.iterdir())==set(i.name for i in (D/'final').iterdir())
            for i in sorted(out.iterdir()):
                pd.testing.assert_frame_equal(pd.read_csv(i),pd.read_csv(D/'final'/i.name),atol=1e-9,rtol=1e-8)
                print('OK',i.name)
