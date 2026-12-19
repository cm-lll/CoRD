"""Exploratory reviewer check for CoRD v2.3.0. No changes to any method.
Run in Python 3.9 with requirements from the public repository:
python -B check_mixture.py path/to/extracted/CoRD-appendix-evidence
The directory should contain hist/, observations/, and methods/.
"""
import sys, json, gzip
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import rel_entr

folder = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(folder/'methods'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cord'))
import forms, estimator, time_cpu
N=24576
seed=777519
nrep=3
def read(f):
    with gzip.open(folder/'hist'/(f+'.gz')) as fin:
        data=json.load(fin)
    total=sum(data.values())
    return {tuple(map(int,k.split(','))):v/total for k,v in data.items()}
def sample(keys,prob,rng):
    v=rng.multinomial(N,prob/prob.sum())
    return {keys[i]:int(v[i]) for i in np.flatnonzero(v)}
def js(x,y):
    m=0.5*(x+y)
    return (rel_entr(x,m)+rel_entr(y,m)).sum()/(2*np.log(2))
def main():
    meta=pd.read_csv(folder/'observations/main.csv').query("block >= 5").drop_duplicates('tag').sort_values('tag')
    assert len(meta)==112 and (meta.groupby(['bank','block']).size()==8).all()
    out=[]
    for j,item in enumerate(meta.itertuples()):
        x=read(f'{item.bank}-{item.block}-ref_0')
        y=read(item.tag)
        keys=sorted(x.keys()|y.keys())
        p,q=[np.asarray([z.get(k,0.) for k in keys]) for z in (x,y)]
        names=[forms.form(k) for k in keys]
        order={k:i for i,k in enumerate(sorted(set(names)))}
        ids=np.asarray([order[k] for k in names])
        groups=lambda a:np.bincount(ids,weights=a)
        r,s=groups(p),groups(q)
        B=js(r,s)
        np.testing.assert_allclose([B,js(p,q)],[item.B,item.J],atol=1e-12)
        # Pooled conditional probabilities. Retain the observed mass of each group on each side.
        m=(p+q)/(r+s)[ids]
        for h,alpha in enumerate([0.,0.25,1.]):
            u=(1-alpha)*r[ids]*m+alpha*p
            v=(1-alpha)*s[ids]*m+alpha*q
            np.testing.assert_allclose([groups(u),groups(v)],[r,s],atol=1e-12)
            J=js(u,v)
            C=J-B
            if alpha==0:
                assert abs(C)<1e-12
                C=0.
            if alpha==1:
                np.testing.assert_allclose(C,item.C,atol=1e-12)
            assert C>=-1e-12
            for rep in range(nrep):
                rng=np.random.default_rng(np.random.SeedSequence([seed,j,h,rep]))
                l=sample(keys,u,rng)
                k=sample(keys,v,rng)
                a=estimator.estimate(l,k)
                joint=time_cpu.joint(l,k)
                direct=time_cpu.direct(l,k)
                half=time_cpu.half(l,k)
                np.testing.assert_allclose(direct,[a['obs']['raw'],a['obs']['raw']+a['B']['raw']],atol=1e-12)
                assert np.isclose(joint[0],max(0.,joint[1]-a['B']['new']))
                out.append(dict(dataset=item.bank,reference=item.block,family=item.family,tag=item.tag,
                                alpha=alpha,rep=rep,B=B,C=C,J=J,cordC=a['obs']['new'],cordJ=a['J'],
                                jointC=joint[0],jointJ=joint[1],directC=direct[0],directJ=direct[1],
                                halfC=half[0],halfJ=half[1],null_only_C=a['obs']['pooled']))
    results=pd.DataFrame(out)
    results.to_csv('mixture_records.csv',index=False)
    summary=[]
    for alpha,g in results.groupby('alpha'):
        for target in ['C','J']:
            cols=[m+target for m in ['cord','joint','direct','half']]
            if target=='C':cols.append('null_only_C')
            err=g[cols].sub(g[target],axis=0)
            bank=err.abs().groupby(g.dataset).mean()
            truth=g[target].mean()
            ae=bank.mean()
            print('alpha',alpha,target,'true',truth,'MAE',ae.round(9).to_dict(),'mean_signed',err.mean().round(9).to_dict())
            print('CoRD wins vs Joint by dataset:',sum(bank.iloc[:,0]<bank.iloc[:,1]),'of 7')
            pct=100*(1-bank.iloc[:,0]/bank.iloc[:,1])
            print('Relative reductions (%) vs joint',round(100*(1-ae.iloc[0]/ae.iloc[1]),2),pct.round(2).to_dict())
            for ds,rows in list(g.groupby('dataset'))+[('Mean',g)]:
                for col in cols:
                    diff=rows[col]-rows[target]
                    summary.append(dict(alpha=alpha,target=target,dataset=ds,method=col,
                            truth=rows[target].mean(),estimate=rows[col].mean(),mae=diff.abs().mean(),
                            signed_error=diff.mean(),n=len(diff)))
    pd.DataFrame(summary).to_csv('mixture_summary.csv',index=False)
if __name__=='__main__':
    main()
