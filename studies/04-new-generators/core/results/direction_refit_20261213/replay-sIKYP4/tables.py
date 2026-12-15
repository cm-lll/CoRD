"""Paired block summaries and verification of the archived PGD outputs."""
import json,gzip
import numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
if __package__:D=D.parents[1]/'results'/D.name
def read(f):return pd.read_csv(f,float_precision='round_trip')
def pgd(t):
    q=pd.concat([read(f) for f in sorted((D/'pgd'/'pieces').glob('*.csv'))])
    assert not q.duplicated(['tag','k']).any()
    r=t[(t.trial==0)&t.k.isin([4,5,6,456])].merge(q,on=['tag','k'],how='left',validate='1:1')
    assert ((r.groups==0)==r.pgd.isna()).all() and len(q)==(r.groups>0).sum()
    r['pgd']=r.pgd.fillna(0.)
    # Check grouped, clipped log scores from archived conditional probabilities.
    vals={}
    for fp in sorted((D/'pgd'/'pieces').glob('*.json.gz')):
        vals.update(json.loads(gzip.decompress(fp.read_bytes())))
    assert len(vals)==len(q)
    pred=dict(zip(zip(q.tag,q.k),q.pgd))
    verified={}
    for fp in sorted((D/'draws').glob('*.json.gz')):
        for tag,k,i,_,f in json.loads(gzip.decompress(fp.read_bytes())):
            if i:continue
            v=1.-np.asarray(vals.pop(tag+'@'+str(k)),float)
            assert v.shape==(2,48)
            ids=np.repeat(f['group'],8)
            u=np.array([v[:,ids==z].mean() for z in ids])
            def score(a,b):
                return max(0.,1.+np.log2(np.clip(np.r_[a,b],1.e-10,1)).mean())
            expected=f['H']*max(0.,score(1-v[0],v[1])-score(1-u,u))
            verified[tag,k]=expected
    assert not vals
    diff=max(abs(pred[key]-value) for key,value in verified.items())
    print('float32 vs archived float64 delta',diff)
    assert diff<1e-5
    r['pgd']=[verified.get(key,0.) for key in zip(r.tag,r.k)]
    return r

import itertools,sys
def save(df,name):
    dest=D/(name+'.csv')
    if __package__:df.to_csv(dest,index=False,float_format='%.13g')
    else:pd.testing.assert_frame_equal(read(dest),df.reset_index(drop=True),check_dtype=False,atol=2e-10,rtol=1e-10)
def summarize(t,prefix=''):
    methods=['pre_amp','half_new','mix_raw','same_sign','no_share','same_rule','new_equal','prev_weighted','strict9','positive_raw','independent_raw','previous','half_three','prev_three','raw_three','no_wedge_test','no_averaging','symmetric_rb','generated_only','unprotected','averaged','rb_raw','allnine','hybrid','new','half','direct','half_cap','half_dual','raw_hybrid','general','dual','dir_only','agree_old','old','strict','local','half_exact','initial','unshrunk','symmetric']
    if 'pgd' in t:methods+=['pgd']
    t=t.copy()
    for m in methods:
        t[m+'_mae']=(t[m]-t.C).abs()
    t['gain']=t.previous_mae-t.new_mae
    t['up']=(t.new>t.previous+1.e-10).astype(int)
    t['down']=(t.new<t.previous-1.e-10).astype(int)
    t['raw_high']=(t.raw_hybrid>.05+1e-10).astype(int)
    t['old_high']=(t.previous>.05+1e-10).astype(int)
    t['new_high']=(t.new>.05+1e-10).astype(int)
    c=['C','H','B','J','gain','up','down','raw_high','old_high','new_high']+methods+[m+'_mae' for m in methods]
    keys=['scenario','k']
    a=t.groupby(keys+['bank','block','tag'])[c].mean()
    b=a.groupby(level=[0,1,2,3]).mean()
    banks=b.groupby(level=[0,1,2]).mean()
    u=banks.groupby(level=[0,1]).mean()
    save(b.reset_index(),prefix+'by_block')
    save(banks.reset_index(),prefix+'by_bank')
    rng=np.random.default_rng(107176)
    rows=[]
    for (sc,k),z in b.groupby(level=[0,1]):
        groups=list(z.groupby(level=2))
        delta=np.stack([rng.choice(g.gain,size=(20000,len(g))).mean(axis=1) for _,g in groups]).mean(axis=0)
        lo,hi=np.quantile(delta,[.025,.975])
        w=z.gain.to_numpy()
        eps=1.e-10
        vals=dict(scenario=sc,k=k,lo=lo,hi=hi,blocks=len(w),won=int((w>eps).sum()),lost=int((w<-eps).sum()),n_banks=len(groups),positive_banks=int((banks.loc[sc,k].gain>eps).sum()))
        if sc=='new_PubMed' and k==6:
            flips=np.array(list(itertools.product([-1,1],repeat=len(w))))
            vals['p2']=np.mean(abs(flips@w)>=abs(w.sum())-eps)
        rows.append(vals)
    out=u.reset_index().merge(pd.DataFrame(rows),on=keys)
    save(out,prefix+'overview')
    print(out.query('k in [6,456]')[['scenario','k','C','previous','new','previous_mae','new_mae','half_mae','gain','won','lost','lo','hi']+(['pgd_mae'] if 'pgd' in t else [])].round(6).to_string(index=False))
    return t
def controls(t):
    zero=t[t.scenario.isin(['self','shapes'])]
    assert zero.C.abs().max()<1.e-10
    rows=[]
    for (sc,k),z in zero.groupby(['scenario','k']):
        for name in ['pre_amp','half_new','mix_raw','same_sign','no_share','same_rule','new_equal','prev_weighted','strict9','positive_raw','independent_raw','previous','half_three','prev_three','raw_three','no_wedge_test','no_averaging','symmetric_rb','generated_only','unprotected','averaged','rb_raw','allnine','new','hybrid','half','direct','raw_hybrid','dual','half_dual','strict','local','initial','half_exact']:
            v=z[name]
            rows.append(dict(scenario=sc,k=k,method=name,n=len(z),active=int((z.groups>0).sum()),above05=int((v>.05+1.e-10).sum()),above01=int((v>.01).sum()),mean=v.mean(),q95=v.quantile(.95),maximum=v.max()))
    df=pd.DataFrame(rows)
    print(df[df.method=='new'].to_string(index=False))
    save(df,'null')
    m=t[t.scenario.isin(['weak','tilt']) & (t.k!=456)]
    assert ((m.capacity>=.04-1e-10)==(m.C>=.04-1.e-10)).all()
    c=m.assign(full=m.C>=.04-1.e-10).groupby(['scenario','k','full']).agg(n=('C','size'),C=('C','mean'),new=('new','mean'),hybrid=('hybrid','mean'),new_mae=('new_mae','mean'),hybrid_mae=('hybrid_mae','mean'),half_mae=('half_mae','mean'),direct_mae=('direct_mae','mean'))
    save(c.reset_index(),'by_capacity')
    z=t[t.scenario.eq('new_PubMed')&t.k.eq(6)].copy()
    assert len(z)==126 and z.block.nunique()==7
    print(z.groupby('block')[['C','new','hybrid','half','hybrid_mae','new_mae','half_mae','gain']].mean().round(6))
    print(c.round(6).to_string())
    group=np.select([z.previous.gt(.05+1e-10)&z.prev_weighted.le(.05+1e-10),z.prev_weighted.gt(.05+1e-10)&z.previous.le(.05+1e-10),z.previous.gt(.05+1e-10),z.unprotected.gt(.05+1e-10)],['newly_capped','released','both_pass','both_capped'],default='already_low')
    cc=z.assign(cause=group).groupby('cause').agg(n=('C','size'),C=('C','mean'),new=('new','mean'),raw=('mix_raw','mean'),previous=('previous','mean'),gain=('gain','mean'),mae=('new_mae','mean'),prev=('previous_mae','mean'),weight=('weight','mean'))
    print(cc);save(cc.reset_index(),'causes')
if __name__=='__main__':
    t=read(D/'scores.csv.gz')
    assert len(t)==36*t.tag.nunique() and not t.duplicated(['tag','k','trial']).any()
    controls(summarize(t))
    if '--partial' not in sys.argv:
        a=pgd(t)
        assert len(a)==4*t.tag.nunique() and a.pgd.notna().all()
        save(a[['tag','k','pgd','chosen']],'pgd_verified')
        summarize(a,'pgd_')
