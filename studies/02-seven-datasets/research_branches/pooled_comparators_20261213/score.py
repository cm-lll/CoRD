"""Recompute held-out scores from probabilities, before joining any exact targets."""
from prepare import *
import pandas as pd
from collections import defaultdict
M=['pgd','aug','wl','curve']
COUNT=['combined','poolhalf','fd','fixed_blend','only_orbit']
def build():
    hist=read(OUT/'probabilities.json.gz')
    fits=pd.read_csv(OUT/'fits.csv').set_index('bank')
    prev=pd.read_csv(OUT/'classifiers.csv').set_index('tag')
    drift=[];log=[]
    assert len(prev)==len(hist)==6189
    for b in banks:
        pc=read(OUT/'pgd/pieces'/f'{b}-5-matched.json.gz')
        alt=read(OUT/'local'/f'{b}-5-local.json.gz')
        logi=read(OUT/'local'/f'{b}-logistic.json.gz')
        assert set(alt)==set(logi) and all(int(k.split('-')[-1])<3 for k in alt)
        ext=read(OUT/'local'/f'{b}-5-later.json.gz')
        ext_logi=read(OUT/'local'/f'{b}-later.json.gz')
        assert set(ext)==set(ext_logi) and all(int(k.split('-')[-1])>=3 for k in ext)
        alt.update(ext);logi.update(ext_logi)
        assert len(alt)==len(pc)-24
        u=fits.at[b,'pgd_weight']
        for tag,k,t,pair,fr in read(OUT/'draws'/(b+'-1.json.gz')):
            keys0=tag+'@5'
            H=fr['H']
            Q=np.asarray([pc[keys0]]+hist[keys0])
            assert Q.shape==(4,2,48) and np.allclose(Q[1],u*Q[0]+(1-u)*Q[3],atol=2.e-15,rtol=0)
            pi=np.repeat(fr['pi'],8)
            assert np.all((pi>0)&(pi<1))
            # Independently verify that the query and generated sides have equal counts per shape.
            if not all(forms.form(tuple(map(int,x.split(','))))==forms.form(tuple(map(int,y.split(',')))) for x,y in zip(*pair)):
                raise ValueError(tag)
            preds=[('history',Q)]
            if tag in alt:
                q=np.asarray(alt[tag])
                z,w=np.array(logi[tag])
                preds.append(('current',np.array([q,u*q+(1-u)*z,w,z])))
            for typ,A in preds:
                assert A.shape==(4,2,48) and np.isfinite(A).all() and A.min()>=0 and A.max()<=1
                prob=np.concatenate([A[:,0],1.-A[:,1]],axis=1)
                bal=H*(1+np.log2(np.clip(prob,1e-10,1)).mean(axis=1))
                # Convert posteriors from equal source probabilities to the design prior.
                z=pi*A/(pi*A+(1-pi)*(1-A))
                h=-pi*np.log2(pi)-(1-pi)*np.log2(1-pi)
                cond=H*(1+((pi*np.log2(np.clip(z[:,0],1e-10,1))+(1-pi)*np.log2(np.clip(1-z[:,1],1e-10,1)))/h).mean(1))
                if typ=='history':
                    drift.append(abs(np.clip(bal,0,H)-prev.loc[tag,M].values))
                if len(tag.split('-'))!=6:continue
                key,num=tag.rsplit('-',1)
                if key.endswith('-equal'):np.testing.assert_allclose(bal,cond,atol=1e-12)
                log.append(dict(key=key,trial=int(num),kind=typ,H=H,**dict(zip(M,bal)),**dict(zip([m+'_prior' for m in M],cond))))
    print('max replay error per method',np.max(drift,axis=0))
    assert np.max(drift)<1.e-10
    a=pd.DataFrame(log).sort_values(['kind','key','trial'])
    assert len(a)==669*18
    a.to_csv(OUT/'signed.csv.gz',index=False)
    c=pd.read_csv(OUT/'counts.csv',float_precision='round_trip')
    parts=[]
    for kind,subset in a.groupby('kind'):
        for k in ([1,3,9] if kind=='history' else [3]):
            tab=subset.copy()
            tab['trial']=tab.trial//k*k
            for m in M:tab[m+'_per']=np.clip(tab[m],0,tab.H)
            grouped=tab.groupby(['key','trial'])
            assert grouped.size().eq(k).all()
            score=grouped.mean(numeric_only=True).reset_index()
            q=c[c.k==k].merge(score,on=['key','trial'],validate='1:1')
            assert len(q)==len(score) and np.allclose(q.H_x,q.H_y,atol=1e-12,rtol=0.)
            q['H']=q.pop('H_x');q.pop('H_y')
            for m in M:
                q[m+'_signed']=q[m]
                q[m]=q[m].clip(0,q.H)
                q[m+'_prior']=q[m+'_prior'].clip(0,q.H)
                q[m+'_guard']=np.where(q.passed,q[m],q[m].clip(upper=.05))
            q['kind']=kind
            parts.append(q)
    raw=pd.concat(parts,ignore_index=True)
    assert len(raw)==669*16
    # C=0 for equal-conditional distributions in the frequency-only arm.
    y=pd.concat([pd.read_csv(d/'targets.csv').assign(cohort=m) for m,d in enumerate(T)])
    s=raw.merge(y[['cohort','arm','tag','bank','block','i','C']],on=['cohort','arm','tag','bank','block','i'],validate='many_to_one')
    assert len(raw)==len(s) and not s.isna().any().any()
    assert s.loc[s.arm.isin(['shapes','self']),'C'].eq(0).all()
    s.to_csv(OUT/'paired.csv.gz',index=False)
    print('reports',len(s))
if __name__=='__main__':build()
