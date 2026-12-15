"""Post-hoc information-matching check: use the same entropy and source odds in empirical JS."""
import numpy as np,pandas as pd
from scipy.special import rel_entr
if __package__:from . import verify as v
else:import verify as v

def empirical(pair,f,weighted):
    idx=np.repeat(f['group'],8)
    odds=np.repeat(f['pi'],8)
    out=0.
    for g in np.unique(idx):
        hit=idx==g
        pri=odds[hit][0] if weighted else .5
        n=hit.sum()
        _,codes=np.unique(np.asarray(pair)[:,hit],return_inverse=True)
        x,y=(np.bincount(z,minlength=codes.max()+1)/n for z in codes.reshape(2,n))
        z=pri*x+(1.-pri)*y
        out+=n*np.sum(pri*rel_entr(x,z)+(1-pri)*rel_entr(y,z))/(-pri*np.log(pri)-(1.-pri)*np.log1p(-pri))
    return f['H']*out/48
def run(out,hgen=False):
    root=v.D/'hgen' if hgen else v.D
    banks=('IMDB','PubMed') if hgen else v.cases.BANKS
    rows=[]
    for b in banks:
        d=root/'sample'/b
        frames=v.p.load(d/'frame.json')
        for tag,pair in v.p.load(d/'inputs.json').items():
            f=frames[tag]
            rows.append(dict(tag=tag,draw_sha=v.p.digest(pair),same_prior=empirical(pair,f,True),balanced=empirical(pair,f,False)))
    data=pd.read_csv(root/'tables'/'paired.csv')
    a=pd.DataFrame(rows).merge(data[data.trial==0],on=['tag','draw_sha'],validate='one_to_one')
    assert len(a)==len(rows)==len(data[data.trial==0])
    np.testing.assert_allclose(a.balanced,a.direct,atol=1e-10,rtol=0)
    out.mkdir(exist_ok=True,parents=True)
    a[['tag','draw_sha','C','new','direct','same_prior']].to_csv(out/'weighted_detail.csv',index=False)
    key=['bank','train'] if hgen else ['cohort','mode','bank','fold']
    cols=['shared','candidate','new','poly','pgd','rebase','counts','direct','same_prior']
    err=a[cols].sub(a.C,axis=0).abs()
    g=err.groupby([a[k] for k in key]).mean().groupby(level=list(range(len(key)-1))).mean()
    g.to_csv(out/'weighted_bank.csv')
    if not hgen:g.groupby(level=[0,1]).mean().to_csv(out/'weighted_mean.csv')
    print('Empirical equal-prior scores reproduced',len(a),flush=True)
if __name__=='__main__':
    run(v.D/'tables')
    if (v.D/'hgen/tables/summary.csv').exists():run(v.D/'hgen/tables',True)
