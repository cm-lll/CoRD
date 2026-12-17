"""Validate every timed CP prediction against original reports. Select grid size by time, never by error."""
import os,sys,json,gzip,math,statistics
from pathlib import Path
import pandas as pd,numpy as np
from statistics import median as med
root=Path(__file__).resolve().parents[2]
out=root/'results'/Path(__file__).resolve().parent.name
def load(f):return json.loads(gzip.decompress(f.read_bytes()))
data=[load(f) for f in sorted((out/'runs').glob('*.json.gz'))]
cpt=[o for o in data if o['kind']=='cp'];hg=[o for o in data if o['kind']=='hg']
def cp():
    assert len(cpt)==167
    x=pd.read_csv(root/'results/pooled_comparators_20261213/paired.csv.gz',float_precision='round_trip')
    y=x[(x.kind=='current')&(x.k==3)].set_index(['key','trial'])
    times=[];pred=[];checks=[]
    for r in cpt:
        tag=r['id'];b,m,block,i=tag.split('-')
        for arm in ('cp','equal'):
            z=r[arm];c=r['exact'][arm]
            meta=dict(tag=tag,bank=b,block=int(block),arm=arm,truth=c)
            for t,l in enumerate(z):
                old=y.loc[(tag+'-'+arm,t*3)]
                checks.append([abs(old.C-c),abs(l['combined']-old.combined),abs(l['poolhalf']-old.poolhalf)])
            for n,reps in [('rel',z),('exact',[r['exact']]),*r['grid'].items()]:
                for j,v in enumerate(reps):
                    times.append(dict(**meta,n=n,rep=j,cpu=v['cpu'],wall=v['wall'],accepted=v['accepted'],proposals=v['proposals'],
                        score=v['combined'] if n=='rel' else v[arm],half=v['poolhalf'] if n=='rel' else v[arm+'_half']))
            for metric in ['cpu','wall']:
                budget=med(v[metric] for v in z)
                ok=[int(n) for n,rr in r['grid'].items() if med(v[metric] for v in rr)<=budget]
                row=dict(**meta,metric=metric,rel_time=budget,exact_time=r['exact'][metric],fit_time=bool(ok),
                    frame_time=med(v[metric] for v in r['grid']['24576']),
                    exact_fits=int(r['exact'][metric]<=budget),
                    combined=np.mean([abs(v['combined']-c) for v in z]),poolhalf=np.mean([abs(v['poolhalf']-c) for v in z]))
                for lab,n in [('frame',24576),('grid',max(ok) if ok else 0)]:
                    if n==0:continue
                    vv=r['grid'][str(n)]
                    row[lab+'_n']=n
                    row[lab+'_time']=med(v[metric] for v in vv)
                    for suffix,col in [('',arm),('_half',arm+'_half')]:
                        assert all(v[col] is not None for v in vv)
                        row[lab+suffix]=np.mean([abs(v[col]-c) for v in vv])
                pred.append(row)
    print('replication errors (truth, frozen, pooled half)',np.max(checks,axis=0))
    assert np.max(checks)<1e-10
    pd.DataFrame(times).to_csv(out/'timing_raw.csv',index=False)
    q=pd.DataFrame(pred)
    q.to_csv(out/'budget_pairs.csv',index=False)
    cols=['truth','combined','poolhalf','frame','frame_half','grid','grid_half','rel_time','exact_time','frame_time','grid_time']
    summary=[]
    for (arm,metric),g in q.groupby(['arm','metric']):
        for bank,d in [('ALL',g),*g.groupby('bank')]:
            y=d.groupby(['bank','block'])[cols].mean()
            v=d[d.fit_time].groupby(['bank','block'])[cols].mean()
            z=dict(arm=arm,metric=metric,bank=bank,pairs=len(d),coverage=d.fit_time.sum(),exact_fits=d.exact_fits.sum(),**y.mean(),med_n=d.grid_n.median(),
                rel_med=d.rel_time.median(),exact_med=d.exact_time.median(),grid_med=d.grid_time.median(),frame_med=d.frame_time.median(),rel_covered=v.combined.mean())
            for col in ['grid','grid_half','frame','frame_half']:
                dif=(v if col.startswith('grid') else y)
                vals=(dif[col]-dif.combined).values
                z[col+'_gain']=vals.mean();z[col+'_wins']=int(sum(vals>0))
                if len(vals)==42:
                    idx=np.random.default_rng(56).integers(0,6,(20000,7,6))+np.arange(7)[None,:,None]*6
                    z[col+'_lo'],z[col+'_hi']=np.quantile(vals[idx].mean(axis=(1,2)),[.025,.975])
            summary.append(z)
    f=pd.DataFrame(summary);f.to_csv(out/'budget_summary.csv',index=False)
    print(f[(f.metric=='cpu')|(f.bank=='ALL')]['arm metric bank pairs coverage exact_fits combined frame frame_half grid grid_half med_n rel_med exact_med grid_med'.split()].round(6).to_string(index=False))
    print(f[(f.bank=='ALL')]['arm metric rel_time exact_time frame_time grid_time grid_wins grid_lo grid_hi grid_half_lo grid_half_hi'.split()].round(6).to_string(index=False))
if __name__=='__main__':cp()

