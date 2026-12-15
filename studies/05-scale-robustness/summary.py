"""Replay scalability and prespecified robustness summaries, all unrounded inputs."""
import os,sys,json,gzip,math,csv,itertools as it,numpy as np,pandas as pd
from collections import Counter
from pathlib import Path
from verify import flat,compute,read
from sources import ring,banks
here=Path(__file__).resolve().parent
local=not (here/'retained').exists()
D=here.parents[1]/'results'/here.name if local else here
old=D.parent/'architecture_transfer_20261214' if local else D
def census(f):
    with open(f) as x:
        n,m=map(int,next(x).split());t=list(map(int,next(x).split()))
        nd=[{} for _ in t]
        for row in x:
            u,v,r=map(int,row.split());nd[u][v]=nd[v][u]=r
    sets={frozenset([u]) for u in range(n)}
    for i in range(4):
        sets={s|{v} for s in sets for u in s for v in nd[u] if v not in s}
    out=Counter()
    for s in sets:
        tr=tuple(sorted(t[u] for u in s))
        k=min(tuple(nd[u].get(v,0) for u,v in it.combinations(a,2)) for a in it.permutations(s) if tuple(t[u] for u in a)==tr)
        if len(set(k)-{0})>1:out[tr+k]+=1
    return out
def controlled():
    import tempfile
    with tempfile.TemporaryDirectory() as x:
        for n in (32,64):ring(Path(x),n)
        data=[]
        for a in ['ref','bcm']:
            u,v=[census(Path(x)/('cycle%d-%s.txt'%(n,a))) for n in (32,64)]
            assert v==u+u
            data.append(u)
        truth=compute(*data)
        print('Exact connected control',truth, [sum(c.values()) for c in data])
        return truth
def save(name,df):
    f=D/(name+'.csv')
    if not local:
        got=pd.read_csv(f)
        pd.testing.assert_frame_equal(df.reset_index(drop=True),got,check_dtype=False,rtol=1e-8,atol=1e-10)
    else:df.to_csv(f,index=False,float_format='%.15g')
def main():
    truth=controlled()
    data=[]
    for f in sorted((D/'retained').glob('*.gz')):
        item=read(f);s=item['report']
        assert s['ok'] and all(q[1]==s['n']//3 for q in s['stats'])
        a,b=map(flat,item['tables']);assert sum(a.values())==sum(b.values())==s['n']
        for smooth,k in [(False,'direct'),(True,'half')]:
            r=compute(a,b,smooth)
            assert abs(s[k]-r[2])<1e-10 and abs(s[k+'_match']-r[3])<1e-10
        data.append({k:v for k,v in s.items() if k!='stats'})
    assert len(data)==139
    df=pd.DataFrame(data);save('runs_retained',df)
    keys=['direct','direct_match','half','half_match']
    out=[]
    for (b,a),d in df.groupby(['bank','arm']):
        x=d[d.rep<5];assert len(x)==5
        if b.startswith('cycle'):
            n=m=int(b[5:])*6
            z=dict(zip(keys,truth[2:4]*2))
        else:
            g=json.loads((D/'graphs'/(b+'.json')).read_text())['ref']
            n,m=g['n'],g['m']
            z=dict.fromkeys(keys,0) if a=='ref' else d[d.rep==5].iloc[0]
        r=dict(bank=b,arm=a,n=n,m=m,medCPU=x.cpu.median(),peakMiB=x.max_worker_kib.max()/1024,attempts=x.attempts.mean()/49152,rho=x.rho.mean())
        for k in keys:
            r[k+'_mean']=x[k].mean();r[k+'_sd']=x[k].std();r[k+'_ref']=z[k]
            r[k+'_dev']=abs(x[k]-z[k]).mean();r[k+'_max']=x[k].max()
        out.append(r)
    scale=pd.DataFrame(out);save('scale',scale)
    print(scale[scale.arm=='bcm'][['bank','n','medCPU','peakMiB','attempts','half_mean','half_dev','half_match_dev','direct_dev','direct_match_dev']].round(6).to_string(index=False))
    print(scale.groupby('arm')[['half_dev','half_match_dev','direct_dev','direct_match_dev']].mean())
    print('self max',df[df.arm=='ref'][keys].max().values,'peaks',df[df.rep<5].max_worker_kib.max()/1024)
    dq=pd.DataFrame([dict(bank=q['bank'],rep=q['rep'],matched=q['matched'],status=q['status'],cpu=q['cpu'],C=q['scores'].get('C',np.nan),half=q['scores'].get('half',np.nan)) for q in (read(f) for f in sorted((D/'conditional').glob('*.gz')))])
    print(dq.status.value_counts())
    if len(dq)==70:
        save('runs_conditional',dq)
        dt=dq.groupby(['bank','matched'],as_index=False).agg(valid=('C','count'),medCPU=('cpu','median'),mean_score=('C','mean'),sd_score=('C','std'))
        save('conditional_stats',dt)
        print(dt.round(5).to_string(index=False))
    x=pd.read_csv(old/'references.csv')
    aux=x[x.family=='gae'].groupby('target')[['mae_combined','mae_pgd','mae_half','mae_direct']].mean().reset_index()
    save('exploratory',aux)
    x=x[x.family!='gae']
    rng=np.random.default_rng(4109690)
    idx=rng.integers(0,6,(20000,7,6))
    out=[];stats=[]
    for target,x1 in x.groupby('target'):
        assert len(x1)==168
        for method in ['pgd','direct','half']:
            y=x1.copy();y['gain']=y['mae_'+method]-y.mae_combined
            g=y.groupby(['bank','block']).gain.mean().to_numpy().reshape(7,6)
            bs=g[np.arange(7)[None,:,None],idx].mean((1,2))
            q=np.quantile(bs,[.025,.975]);r=dict(target=target,vs=method,gain=g.mean(),lo=q[0],hi=q[1],banks=int((g.mean(1)>0).sum()))
            for key in ['bank','family']:
                vals=[]
                for unit in sorted(y[key].unique()):
                    gain=y.loc[y[key]!=unit,'gain'].mean()
                    vals.append(gain)
                    out.append(dict(target=target,vs=method,group=key,omitted=unit,gain=gain))
                r['min_'+key]=min(vals);r['max_'+key]=max(vals)
            stats.append(r)
    save('deletions',pd.DataFrame(out));save('robust',pd.DataFrame(stats))
    print(pd.DataFrame(stats).round(6).to_string(index=False))
    du=pd.read_csv(old/'contrasts.csv');k=du[du.unit=='seed']
    assert len(k)==84 and sum(k.J*k.truth<0)==17
    ks=k.groupby(['bank','block'])[['J','truth']].mean()
    assert len(ks)==42 and sum(ks.J*ks.truth<0)==6
    print('range',k[['J','truth']].agg(['min','max']));print('reversals by dataset', k[k.J*k.truth<0].bank.value_counts().to_dict())
    print('OK')
if __name__=='__main__':main()
