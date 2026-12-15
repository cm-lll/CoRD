"""Post-lock audit. Exact laws are not imported by the estimator."""
import numpy as np, pandas as pd
import gzip,json,sys
from concurrent.futures import ProcessPoolExecutor
if __package__:
    from . import generate as g,wedge,tables
else:
    import generate as g,wedge,tables
D=g.D
def work(task):
    g.forms.install(g.p)
    bank,b,h=task
    draws=json.loads(gzip.decompress((D/'draws'/f'{bank}-{b}.json.gz').read_bytes()))
    result=[]
    for tag,m,P,Q in g.pairings(task):
        if m in ['self','shapes']:continue
        sets=[]
        for k in [4,5,6]:
            a,q=P[k],Q[k]
            if m in ['weak','tilt']:
                salt=('' if k==5 else f'scale{k}-')+'guard-12131740-pref-confirm-'+tag
                q,_=(g.p.weak if m=='weak' else g.cases.tilt)(a,salt)
            obs,C,B=g.p.rows(a,q,m)
            vals=[]
            for shape,r,s,keys,u,v in obs:
                x,y=np.diff(u,prepend=0),np.diff(v,prepend=0)
                ws=np.array([wedge.wedge(tuple(map(int,z.split(',')))) for z in keys])
                xx,yy=np.bincount(ws,weights=x),np.bincount(ws,weights=y)
                base=g.p.js(r,s)
                full=g.p.jsvec(r*x,s*y)-base
                kept=g.p.jsvec(r*xx,s*yy)-base
                assert -1e-10<=kept<=full+1e-10
                vals.append([.5*(r+s)-base,full,kept,kept if (x-y)@ws>1e-10 else 0.,kept if (x-y)@ws < -1e-10 else 0.])
            z=np.asarray(vals).reshape(-1,5)
            assert abs(z[:,1].sum()-C)<1.e-9
            sets.append(z)
        for k,v in zip([4,5,6,456],sets+[np.vstack(sets)/3]):
            H,full,keep,direction,reverse=v.sum(0)
            rows=[(j,fr) for t,size,j,pair,fr in draws if t==tag and size==k]
            if not rows:assert len(v)==0
            for j,fr in (rows or [(j,None) for j in range(9)]):
                true_groups=0.
                if fr is not None:
                    assert abs(H-fr['H'])<1.e-10
                    slots=v[fr['group']]
                    true_groups=H*np.mean(slots[:,1]/slots[:,0])
                result.append(dict(tag=tag,k=k,trial=j,full=full,kept=keep,pos=direction,neg=reverse,truth_groups=true_groups))
    return result

def main(workers):
    tab=tables.read(D/'targets.csv')
    jobs=list(set((t.bank,t.block,t.mode=='hgen') for t in tab.itertuples()))
    assert len(jobs)==67
    with ProcessPoolExecutor(workers) as pool:
        out=pd.DataFrame([r for z in pool.map(work,sorted(jobs)) for r in z])
    scores=tables.read(D/'scores.csv.gz')
    scores=scores[~scores.scenario.isin(['self','shapes'])]
    z=scores.merge(out,on=['tag','trial','k'],validate='1:1')
    assert len(z)==len(out)==len(scores) and (z.full-z.C).abs().max()<1.e-9
    z['allocation']=(z.truth_groups-z.C).abs()
    for name in ['previous','new','unprotected','half','half_three']:
        z[name+'_within']=(z[name]-z.truth_groups).abs()
    cols=['C','kept','pos','neg','allocation','previous_within','new_within','unprotected_within','half_within','half_three_within']
    t=z.groupby(['scenario','k','bank','block'])[cols].mean().groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    t['fraction']=t.kept/t.C
    t['fraction_pos']=t.pos/t.C
    print(t.query("k in [6,456]").round(5).to_string())
    tables.save(t.reset_index(),'projection')
    tables.save(out,'exact_slots')
    z['pattern']=np.select([z.kept<1.e-10, np.minimum(z.pos,z.neg)>=.1*z.kept,z.pos>z.neg],
                        ['no_signal','mixed','mostly_positive'],default='other')
    for m in ['new','previous','same_sign','no_share','half_new','prev_weighted','mix_raw']:
        z[m+'_err']=(z[m]-z.C).abs()
    a=z.groupby(['scenario','k','pattern','tag'])[['C','pos','neg']+[m for m in z if m.endswith('_err')]].mean()
    t=a.groupby(level=[0,1,2])
    tables.save(t.mean().join(t.size().rename('pairs')).reset_index(),'by_direction')
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 8)
