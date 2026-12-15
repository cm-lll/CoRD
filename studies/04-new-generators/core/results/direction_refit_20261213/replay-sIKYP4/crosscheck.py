"""Paired contrasts on the very same queries, with base graph / training clustering."""
import json,hashlib
import numpy as np,pandas as pd
if __package__:from . import tables
else:import tables
D=tables.D
EPS=1.e-10
def verify():
    files=sorted((D/'pgd'/'selection').glob('*.json'))
    assert len(files)==28
    for cfg in files:
        x=json.loads(cfg.read_bytes())
        src=(D/'pgd'/'fit'/cfg.name).read_bytes()
        assert hashlib.sha256(src).hexdigest()==x['history_sha']
        assert np.shape(json.loads(src)['history'])==(4,2,48)
        assert np.shape(list(x['cv'].values()))==(6,4)
        assert max(x['cv'],key=lambda c:np.mean(x['cv'][c]))==x['chosen']
    t=tables.read(D/'scores.csv.gz')
    assert (t.groupby('trial').threshold.sum()<=.05+EPS).all()
    a=t[t.trial==0].merge(tables.read(D/'pgd_verified.csv'),on=['tag','k'],validate='1:1')
    assert len(a)==len(t)//9==2216
    assert (a.chosen.isna()==(a.groups==0)).all()
    for row in a[a.groups>0].itertuples():
        assert row.chosen==json.loads((D/'pgd'/'selection'/f'{row.bank}-{row.k}.json').read_text())['chosen']
    rows=[];bench=[];controls=[];rng=np.random.default_rng(658114)
    for label,data in [('first',a),('nine',t)]:
        base=['half','half_new','previous','prev_weighted','new_equal','no_share','same_sign','mix_raw','strict9','direct']+(['pgd'] if label=='first' else [])
        measures=['new']+base
        for (s,k),d in data.groupby(['scenario','k']):
            if s in ['self','shapes']:
                for m in measures:
                    v=d[m]
                    controls.append(dict(sample=label,scenario=s,k=k,method=m,rows=len(d),active=(d.groups>0).sum(),mean=v.mean(),above05=(v>.05+EPS).sum(),at05=(abs(v-.05)<EPS).sum(),max=v.max()))
                continue
            d=d.copy()
            for m in measures:d[m+'_err']=abs(d[m]-d.C)
            cols=['C']+measures+[m+'_err' for m in measures]
            b=d.groupby(['bank','block','tag'])[cols].mean().groupby(level=[0,1]).mean()
            u=b.groupby(level=0).mean()
            for bank,row in u.iterrows():
                v=d[d.bank==bank]
                bench.append(dict(sample=label,scenario=s,k=k,bank=bank,pairs=v.tag.nunique(),active_pairs=v[v.groups>0].tag.nunique(),**row.to_dict()))
            blocks=[q for _,q in b.groupby(level=0)]
            rep=[rng.integers(0,len(g),(20000,len(g))) for g in blocks]
            for m in base:
                gain=u[m+'_err']-u.new_err
                values=[(g[m+'_err']-g.new_err).to_numpy() for g in blocks]
                boot=np.mean([v[idx].mean(1) for v,idx in zip(values,rep)],0)
                lo,hi=np.quantile(boot,[.025,.975])
                f=np.concatenate(values)
                rows.append(dict(sample=label,scenario=s,k=k,method=m,new_mae=u.new_err.mean(),base_mae=u[m+'_err'].mean(),gain=gain.mean(),lo=lo,hi=hi,banks=len(u),wins=(gain>EPS).sum(),losses=(gain<-EPS).sum(),ties=(abs(gain)<=EPS).sum(),blocks=len(f),bwin=(f>EPS).sum(),bloss=(f<-EPS).sum(),joint_wins=(u.new_err+EPS<u[[n+'_err' for n in ['half','half_new']+(['pgd'] if label=='first' else [])]].min(axis=1)).sum()))
    tab=pd.DataFrame(rows)
    tables.save(tab,'matched')
    tables.save(pd.DataFrame(controls),'control_check')
    tables.save(pd.DataFrame(bench),'bank_check')
    print('validated 28 fits and first-draw pairs',len(a),'with estimates',a.chosen.notna().sum())
    print(tab.query('sample=="first" and k==456 and method=="pgd"').round(6).to_string(index=False))
if __name__=='__main__':verify()
