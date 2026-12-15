"""HGEN archival transfer. Freeze the estimator and evaluate conditional on a report being feasible."""
import numpy as np, pandas as pd
from cost import out,hg,load,root
from pathlib import Path
import sys
sys.path.insert(0,str(root/'research_branches/smoothing_second_20261213'))
from standalone import pooled,init
init()
pgd={};seen=set()
for f in (out/'local').glob('*-5-local.json.gz'):pgd.update(load(f))
should_score=len(pgd)>0 and '--pre' not in sys.argv
if should_score:assert len(list((out/'local').glob('*-5-local.json.gz')))==2
rows=[]
assert len(hg)==50
for o in hg:
    key=o['id']
    for arm in ['cp','equal','self']:
        for j,r in enumerate(o[arm]):
            C=o['exact'][arm] if arm!='self' else 0.
            seed=int(key.split('-')[2])
            entry=dict(bank=o['bank'],arm=arm,seed=seed,tag=key,trial=j*3,truth=C,rho=o['exact']['rho'],empty=sum(1 for x,y in r['draws'] if y is None),
                       available=not r.get('unavailable',False))
            rows.append(entry)
            if not entry['available']:continue
            z=pooled([(None,None,None,None,a,b,None) for a,b in r['draws']])
            assert abs(z['poolhalf']-r['poolhalf'])<1e-12
            entry.update(combined=r['combined'],poolhalf=r['poolhalf'],direct=z['fd'])
            if not should_score:continue
            scores=[];prior=[]
            for t,(pair,fr) in enumerate(r['draws']):
                code=f'{key}-{arm}-{j}-{t}'
                seen.add(code)
                p=np.array(pgd[code])
                assert p.shape==(2,48) and (p>=0).all() and (p<=1).all()
                pr=np.r_[p[0],1-p[1]]
                scores.append(fr['H']*(1+np.log2(np.clip(pr,1e-10,1)).mean()))
                pi=np.repeat(fr['pi'],8)
                a=pi*p/(pi*p+(1-pi)*(1-p))
                h=-pi*np.log2(pi)-(1-pi)*np.log2(1-pi)
                prior.append(fr['H']*(1+((pi*np.log2(np.clip(a[0],1e-10,1))+(1-pi)*np.log2(np.clip(1-a[1],1e-10,1)))/h).mean()))
            limit=np.mean([fr['H'] for a,fr in r['draws']])
            entry['pgd']=np.clip(np.mean(scores),0,limit)
            entry['pgd_prior']=np.clip(np.mean(prior),0,limit)
if should_score:assert seen==set(pgd)
x=pd.DataFrame(rows)
methods=['direct','poolhalf','combined']+(['pgd','pgd_prior'] if should_score else [])
if (out/'frame_pairs.csv').exists():
    f=pd.read_csv(out/'frame_pairs.csv').query('kind=="hg"')
    x=x.merge(f[['arm','tag','trial','direct','half']].rename(columns={'direct':'frame','half':'frame_half'}),on=['arm','tag','trial'],validate='1:1')
    methods+=['frame','frame_half']
y=x.copy()
y[methods]=y[methods].sub(y.truth,axis=0).abs()
valid=y[y.available]
if should_score:
    x.to_csv(out/'hgen/reports.csv',index=False)
    valid.groupby(['bank','arm','seed'])[['truth']+methods].mean().to_csv(out/'hgen/training_errors.csv')
def hierarchical(a):
    return a.groupby(['seed','tag'])[['truth']+methods].mean().groupby('seed').mean()
summ=[]
for (bank,arm),d in y.groupby(['bank','arm']):
    for label,t in [('all',d)]+([('initial',d[d.seed<2026121601]),('additional',d[d.seed>=2026121601])] if bank=='PubMed' else []):
        fit=t[t.available]
        per=hierarchical(fit);avg=per.mean()
        allslots=hierarchical(t)
        rng=np.random.default_rng(933)
        idx=rng.integers(0,len(per),size=(20000,len(per)))
        rec=dict(bank=bank,arm=arm,part=label,available=len(fit),total=len(t),fits=len(per),outputs=fit.tag.nunique(),empty=t['empty'].sum(),
                 truth_missing=t.loc[~t.available,'truth'].mean(),alltruth=allslots.truth.mean(),**avg)
        for m in methods:
            rec[m+'_mean']=hierarchical(x.loc[fit.index])[m].mean()
            diff=per[m]-per.combined
            rec[m+'_wins']=sum(diff>1.e-12)
            rec[m+'_lo'],rec[m+'_hi']=np.quantile(diff.values[idx].mean(axis=1),[.025,.975])
            if m.startswith('frame'):rec[m+'_all']=allslots[m].mean()
        summ.append(rec)
s=pd.DataFrame(summ)
if should_score:s.to_csv(out/'hgen/summary.csv',index=False)
print(s[['bank','arm','part','available','total','fits','outputs','truth','truth_missing']+methods+['poolhalf_wins','poolhalf_lo','poolhalf_hi']].round(7).to_string(index=False))
print(x[~x.available].to_string(index=False))

