"""Equal banks, equal reference networks within bank. No repeated draw counted as a new network."""
from score import *
from functools import lru_cache
ALL=COUNT+M+['combined_raw','Fguard']+[m+'_guard' for m in M]+[m+'_per' for m in M]+[m+'_prior' for m in M]
@lru_cache(None)
def weights(count):
    rng=np.random.default_rng(634)
    if min(count)==6:
        idx=rng.integers(0,6,(20000,7,6))
        s=[idx[:,j] for j in range(7)]
    else:s=[rng.integers(0,n,(20000,n)) for n in count]
    return [np.stack([(x==j).mean(1) for j in range(n)],1) for x,n in zip(s,count)]
def summarize():
    s=pd.read_csv(OUT/'paired.csv.gz',float_precision='round_trip')
    res=[];nulls=[];refs=[]
    for (kind,k,arm),v in s.groupby(['kind','k','arm']):
        assert len(v)==(168 if arm=='self' else 167)*(9//k)
        w=dict(kind=kind,k=k,arm=arm)
        if arm in ('self','shapes'):
            for b,t in [('ALL',v),*v.groupby('bank')]:
                for m in ALL:
                    a=t[m]
                    nulls.append(dict(**w,bank=b,method=m,n=len(t),mean=a.mean(),peak=a.max(),above=int((a>.05).sum()),at=int((a==.05).sum()),zero=int((a==0).sum())))
            continue
        sets={'both':v}
        if k==3:sets.update(confirm=v[v.cohort==0],replicate=v[v.cohort==1],complete=v[~((v.bank=='Hetionet')&(v.block==6))],initial=v[v.trial==0],later=v[v.trial>=3])
        for subset,t in sets.items():
            y=t[ALL].sub(t.C,axis=0).abs()
            ed=y.groupby([t.bank,t.block]).mean().sort_index()
            sc=t.groupby(['bank','block'])[['C']+ALL].mean().sort_index()
            assert ed.index.equals(sc.index)
            if subset=='both':refs.append(ed.reset_index().assign(**w))
            n=tuple(len(ed.loc[b]) for b in banks)
            assert min(n)>=5 and max(n)==6
            A=np.stack([mat@ed.loc[b].values for b,mat in zip(banks,weights(n))],1)
            means=ed.groupby(level=0).mean().loc[banks].values
            scores=sc.groupby(level=0).mean().loc[banks].values
            filters=[('ALL',np.ones(7,bool)),('omit-PubMed',np.array(banks)!='PubMed')]
            if subset in ('both','confirm','replicate','initial','later'):filters.extend((b,np.array(banks)==b) for b in banks)
            for b,keep in filters:
                g=t[t.bank.isin(np.array(banks)[keep])]
                sc1=scores[keep].mean(axis=0)
                mae=means[keep].mean(axis=0)
                m0=mae[0]
                sample=A[:,keep].mean(axis=1)
                lo,hi=np.quantile(sample-sample[:,0,None],[.025,.975],axis=0)
                dif=ed.loc[np.array(banks)[keep]].values
                dif-=dif[:,0,None].copy()
                for j,m in enumerate(ALL):
                    res.append(dict(**w,subset=subset,bank=b,method=m,reports=len(g),refs=len(dif),truth=sc1[0],estimate=sc1[j+1],mae=mae[j],rel_mae=m0,
                        gain=mae[j]-m0,lo=lo[j],hi=hi[j],pct=100*(1-m0/mae[j]) if mae[j]>0 else None,wins=int((dif[:,j]>1e-12).sum()),
                        ties=int((abs(dif[:,j])<=1e-12).sum()),losses=int((dif[:,j]<-1e-12).sum()),zeros=(g[m]==0.).sum()))
    h=pd.DataFrame(res);n=pd.DataFrame(nulls)
    h.to_csv(OUT/'contrasts.csv',index=False)
    n.to_csv(OUT/'zeros.csv',index=False)
    pd.concat(refs).to_csv(OUT/'reference_errors.csv',index=False)
    sub=h[(h.k==3)&(h.subset=='both')&h.method.isin(COUNT+M)]
    table=sub.pivot(index=['kind','arm','bank'],columns='method',values='mae')[['pgd','aug','wl','curve','fd','poolhalf','fixed_blend','combined']]
    table.to_csv(OUT/'by_bank.csv')
    print(table.round(6).to_string())
    z=h[(h.bank=='ALL')&(h.k==3)&(h.subset=='both')]
    z.to_csv(OUT/'main.csv',index=False)
    print(z[z.method.isin(M+['poolhalf','combined','fixed_blend'])]['kind arm method truth estimate mae gain lo hi pct wins zeros'.split()].round(6).to_string(index=False))
    z=n[(n.k==3)&(n.bank=='ALL')&n.method.isin(M+['poolhalf','combined','fd'])]
    z.to_csv(OUT/'main_zeros.csv',index=False)
    original=OUT/'initial_check.csv'
    if original.exists():
        one=pd.read_csv(original).query('kind=="current"')
        saved=h[(h.k==3)&(h.kind=='current')&(h.bank=='ALL')&(h.subset=='initial')]
        check=one.merge(saved,on=['method','arm'],validate='1:1')
        assert len(check)==len(one) and (check.mae_x-check.mae_y).abs().max()<1e-12
        print('Verified unmodified current-pair trial 0 results')
    print(z.round(6).to_string(index=False))
    prev=OUT.parent/'smoothing_gap_20261213/main.csv'
    if prev.exists():
        t=pd.read_csv(prev)
        g=sub[(sub.method=='poolhalf')&(sub.kind=='history')].merge(t,on=['arm','bank'],validate='1:1')
        assert len(g)==18 and abs(g.rel_mae-g.mae_y).max()<1.e-12 and abs(g.mae_x-g.base).max()<1.e-12
        print('Recovered all 18 aggregates for the two previous methods.')
if __name__=='__main__':summarize()
