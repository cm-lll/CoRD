"""Recompute the post hoc total local discrepancy from the cross-generator study."""
from pathlib import Path
import sys, json, gzip
import numpy as np
import pandas as pd
here = Path(__file__).resolve().parent
D = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here/'studies'/'04-new-generators'
O = Path(sys.argv[2]).resolve() if len(sys.argv)>2 else here/'outputs'/'total-local'
O.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(D))
from verify import compute,flat,law,js
def read(name):return json.loads(gzip.decompress(name.read_bytes()))
raw=pd.read_csv(D/'reports.csv',float_precision='round_trip')
# The group-only diagnostic sets the within-group term to zero.
# err_B compares against B itself, err_omit compares the same estimate against J.
# PGD is the previously refitted conditional estimator. No marginal PGD model is trained.
obs=raw[(raw.target=='obs')].copy()
assert len(obs)==1260 and obs.available.all()
rows=[]
for tag,f in obs.groupby('id'):
    z=read(D/'hist'/(tag+'.gz'))
    r=read(D/'runs'/(tag+'.json.gz'))
    assert len(z)==4 and len(r['rows'])==3
    bank,block=r['meta']['bank'],r['meta']['block']
    ref=read(D/'hist'/(f'{bank}-{block}-ref_0.gz'))
    J,B,C,_,_=compute(flat(ref),flat(z[0]))
    assert np.allclose(f.J,J,atol=1e-11,rtol=0) and np.allclose(f.B,B,atol=1e-11,rtol=0)
    assert np.allclose(f.truth,C,atol=1e-11,rtol=0)
    for rr,(a,b) in zip(r['rows'],z[1:]):
        y=f[f.trial==rr['trial']]
        assert len(y)==1
        y=y.iloc[0]
        aa,bb=flat(a),flat(b)
        assert sum(aa.values())==sum(bb.values())==24576
        jr,bhat,cr,_,_=compute(aa,bb)
        assert abs(jr-bhat-y.unregularized)<1e-10
        assert abs(jr-js(law(aa),law(bb)))<1e-12
        assert abs(compute(aa,bb,True)[0]-bhat-y.reuse)<1e-10
        x={key:y[key] for key in ['family','bank','block','i','id','trial']}
        x.update(J=J,B=B,C=C,bhat=bhat,joint=jr,err_B=abs(B-bhat),err_omit=abs(J-bhat))
        for key in ['combined','pgd','prior','direct','half','unregularized','reuse']:
            jhat=bhat+y[key]
            assert -1.e-12<=jhat<=1+1.e-12
            x['estimate_'+key]=jhat
            x['err_'+key]=abs(jhat-J)
            x['signed_'+key]=jhat-J
            x['align_'+key]=abs(y[key]-C)
        rows.append(x)
df=pd.DataFrame(rows)
df.to_csv(O/'joint-by-report.csv',index=False,float_format='%.15g')
out=df.groupby(['bank','block','family','id']).mean(numeric_only=True).reset_index()
refs=out.groupby(['bank','block','family']).mean(numeric_only=True).reset_index()
assert len(out)==420 and len(refs)==210 and len(df)==1260
main=refs[refs.family!='gae']
assert len(main)==168
df0=df[df.family!='gae']
assert len(df0)==1008
cols=['J','C','err_B','err_omit','err_pgd','err_prior','err_direct','err_half','err_combined','err_unregularized','err_reuse']
for g in ['family','bank']:
    t=(refs if g=='family' else main).groupby(g)[cols].mean()
    t.loc['planned mean']=main[cols].mean()
    print(t.round(7).to_string());t.to_csv(O/('joint-by-'+g+'.csv'))
idx=np.random.default_rng(4109690).integers(0,6,(20000,7,6))
data=[]
for k in ['pgd','prior','direct','half','omit','unregularized','reuse']:
    diff=main['err_'+k]-main.err_combined
    gain=main[['bank','block','family']].assign(delta=diff)
    u=gain.groupby(['bank','block']).delta.mean().values.reshape(7,6)
    lo,hi=np.quantile(u[np.arange(7)[None,:,None],idx].mean((1,2)),[.025,.975])
    data.append(dict(baseline=k,min_drop_bank=(gain.groupby('bank').delta.mean().sum()-gain.groupby('bank').delta.mean().max())/6,vs_model=diff.mean(),lo=lo,hi=hi,banks=int((u.mean(1)>0).sum()),cells=int((gain.groupby(['bank','family']).delta.mean()>0).sum())))
t=pd.DataFrame(data)
print(t.round(7).to_string(index=False))
t.to_csv(O/'paired-total.csv',index=False)
print('conditional MAE',main[['align_pgd','align_combined']].mean().to_dict())
assert np.allclose([main.err_pgd.mean(),main.err_combined.mean(),main.err_unregularized.mean(),main.err_reuse.mean(),main.err_omit.mean()],[.008705972900,.005614893040,.003730194973,.003077570206,.019351114866],rtol=0,atol=1.e-10)
assert t.iloc[0].banks==7 and t.iloc[0].cells==18
print('Verified total local JS on 336 planned and 84 additional outputs.')

