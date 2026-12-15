"""Recheck the signed and clipped scores, aggregation, exclusions and sampling checks."""
from cost import *
from collections import defaultdict
import sys
sys.path.insert(0,str(root/'research_branches/smoothing_second_20261213'))
import standalone
a=pd.read_csv(out/'ablation.csv')
z=pd.read_csv(out/'hgen/summary.csv')
f=pd.read_csv(out/'frame_pairs.csv')
t=pd.read_csv(out/'budget_summary.csv')
assert len(f)==2454 and len(a)==288 and len(z)==12
assert len(pd.read_csv(out/'audit_reports.csv'))==2007
assert len(pd.read_csv(out/'small_pairs.csv'))==167
def ck(x,y,tol=5.1e-7):
    assert np.allclose(x,y,atol=tol,rtol=0.),(x,y)
for arm,true,mae,u,d,h,raw,smooth in [('cp',.016507,.003293,.003460,.000500,.000441,.001178,.000758),('equal',.052883,.007619,.007744,.001454,.001710,.003448,.002649)]:
    b=a[(a.arm==arm)&(a.bank=='ALL')].set_index('method')
    ck(b.at['combined','C'],true)
    ck(b.at['combined','mae'],mae)
    ck(b.at['uniform','mae'],u)
    w=t[(t.bank=='ALL')&(t.arm==arm)&(t.metric=='cpu')].iloc[0]
    assert w.coverage==167 and w.grid_wins==0
    ck([w.grid,w.grid_half],[d,h])
    q=f[(f.kind=='cp')&(f.arm==arm)].copy()
    assert len(q)==501 and q.hash_checks.sum()==167*18
    for k,v in [('direct',raw),('half',smooth)]:
        q['err']=abs(q[k]-q.truth)
        m=q.groupby(['bank','block']).err.mean().groupby('bank').mean()
        ck(m.mean(),v)
        ref=a[(a.arm==arm)&(a.method=='combined')].set_index('bank').mae
        assert (m<ref.loc[m.index]).all()
for b,s1,s2 in [('IMDB',.0001695,.002510),('PubMed',.010662,.026915)]:
    r=z[(z.bank==b)&(z.part=='all')].set_index('arm')
    ck(r.loc[['cp','equal'],'combined'],[s1,s2],1.1e-6)
    assert (r.loc[['cp','equal'],'pgd']>r.loc[['cp','equal'],'combined']).all()
    assert (r.loc[['cp','equal'],'available']==(51 if b=='IMDB' else 96)).all()
h=0
for o in hg:
    for arm in ('cp','equal','self'):
        for report in o[arm]:
            if report.get('unavailable',False):
                assert any(f is None for _,f in report['draws'])
                continue
            v=standalone.score_trials(report['draws'])
            ck([v['C'],v['half']],[report['combined'],report['poolhalf']],1e-12)
            h+=1
assert h==444
print('Verified 2007 CP estimator replays, 1002 timed CP reports, 2454 frame rows and 444 available HGEN reports.')

