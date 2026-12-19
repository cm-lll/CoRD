"""CoRD v2.3.0 diagnostic. Only the largest shared multi-alignment group is allowed to differ."""
from check_proposals import *
from collections import defaultdict
import gzip,json
from scipy.special import rel_entr
def truth(k):
    with gzip.open(root/'hist'/(k+'.gz')) as f:
        d=json.load(f)
    return forms.cells({tuple(map(int,j.split(','))):s/sum(d.values()) for j,s in d.items()})
def choose(row):
    x=truth(f'{row.bank}-{row.block}-ref_0')
    y=truth(row.tag)
    pairs=[]
    for g in sorted(x.keys()&y.keys()):
        l,r=x[g],y[g]
        ks=sorted(l.keys()|r.keys())
        if len(ks)<2:continue
        a,b=[np.array([d.get(i,0.) for i in ks]) for d in (l,r)]
        p,q=a.sum(),b.sum()
        c=(p+q)*.5*e.llr(a/p,b/q,p/(p+q)).sum()
        pairs.append((min(p,q),g,c))
    if not pairs:return None,0.
    _,g,c=max(pairs,key=lambda h:h[0])
    return g,max(c,0.)
def main():
    results=[]
    obs=pd.read_csv(root/'observations/main.csv')
    for bank in sorted(obs.bank.unique()):
        base=Path(sys.argv[3])
        rec=pd.read_csv(base/(bank+'.csv'))
        with np.load(base/(bank+'.npz')) as a:
            keys=[tuple(map(int,x.split(','))) for x in a['keys']]
            ptr=a['ptr']; idx=a['idx']; z=a['counts'].sum(axis=0)
        cache={}
        def load(i):
            area=slice(*ptr[i:i+2])
            return [{keys[j]:int(v) for j,v in zip(idx[area],r) if v} for r in z[:,area]]
        for (tag,trial),ds in rec[rec.control.isin(['real','groups'])].groupby(['tag','trial']):
            if tag not in cache:cache[tag]=choose(next(ds.itertuples()))
            g,c=cache[tag]
            if g is None:continue
            real,ctrl=[load(ds.index[ds.control==k][0]) for k in ('real','groups')]
            mask=lambda k:forms.form(k)==g
            rest=[{k:n for k,n in d.items() if not mask(k)} for d in ctrl]
            mixed=[{**off,**{k:n for k,n in d.items() if mask(k)}} for d,off in zip(real,rest)]
            N=24576
            assert all(sum(d.values())==N for d in mixed)
            c0=e.estimate(*ctrl)
            a=e.estimate(*mixed)
            np.testing.assert_allclose(c0['B']['new'],a['B']['new'],atol=1e-11)
            v=new_scores(*mixed)
            # Other groups have exactly the same realized counts in the two paired arms.
            # Replace selected group with its single artificial shared alignment to
            # obtain the frozen noise terms outside it, without changing N or the group masses.
            key=next(iter({i for d in real+ctrl for i in d if mask(i)}),None)
            fixed=[{**t,**({key:N-sum(t.values())} if sum(t.values())<N else {})} for t in rest]
            b=e.estimate(*fixed)['obs']
            delta=(c0['obs']['weight']-a['obs']['weight'])*(b['noise']-b['base'])
            results.append(dict(bank=bank,tag=tag,trial=trial,block=ds.block.iloc[0],C=c,cordC=v['defaultC'],groupC=v['groupC'],
                lambda0=c0['obs']['weight'],lambda1=a['obs']['weight'],delta_rest=delta))
    d=pd.DataFrame(results)
    d['global_mae']=abs(d.cordC-d.C);d['pergroup_mae']=abs(d.groupC-d.C)
    assert len(d)==1008
    np.testing.assert_allclose(d[["lambda0","lambda1","delta_rest"]].mean(),
                               [0.9011485298816377,0.34815224441069553,5.909968722e-5],atol=1e-10)
    assert (d.delta_rest>1e-12).sum()==589
    d.to_csv('one_group.csv',index=False)
    keys=['C','cordC','groupC','lambda0','lambda1','delta_rest','global_mae','pergroup_mae']
    print(d.groupby('bank')[keys].mean().round(8).to_string())
    for sub in [d,d[d.block>=5]]:
        print('n',len(sub),'C>0',sum(sub.C>1e-12),sub[keys].mean().to_dict())
        print('delta > 1e-12',sum(sub.delta_rest>1e-12),'quantiles',sub.delta_rest.quantile([.1,.5,.9]).to_dict())
if __name__=='__main__':main()
