"""Independent audit of signs, sample accounting and grouped means."""
from prepare import *
import pandas as pd
import hashlib
import scipy,sklearn
def audit():
    t=pd.read_csv(OUT/'paired.csv.gz',float_precision='round_trip')
    scores=pd.read_csv(OUT/'signed.csv.gz')
    assert len(t)==669*16 and len(scores)==2*6021
    a=t.query('k==3')
    for c in ['combined','poolhalf','fd','H','C']:
        v=a.pivot(index=['key','trial'],columns='kind',values=c)
        assert np.array_equal(v.current,v.history)
    for s in ('history','current'):
        ids=scores[scores.kind==s].sort_values(['key','trial'])
        a0=a[a.kind==s].sort_values(['key','trial'])
        for c in ['pgd','aug','wl','curve']:
            pred=np.maximum(0,ids[c].values.reshape(-1,3).mean(axis=1))
            assert abs(pred-a0[c].values).max()<1e-12
        assert len(a0)==2007 and len(a0.key.unique())==669
    facts=[]
    n=0
    replay=pd.read_csv(OUT/'main.csv')
    for b in banks:
        cv=json.loads((R/'pgd/selection'/f'{b}-5.json').read_bytes())
        tr=R/'pgd/fit'/f'{b}-5.json'
        assert cv['history_sha']==hashlib.sha256(tr.read_bytes()).hexdigest()
        assert np.shape(json.loads(tr.read_bytes())['history'])==(4,2,48)
        assert len(cv['cv'])==6 and all(len(t)==4 for t in cv['cv'].values())
        assert np.isclose(max(np.mean(z) for z in cv['cv'].values()),np.mean(cv['cv'][cv['chosen']]))
        pred=read(OUT/'pgd/pieces'/f'{b}-5-matched.json.gz')
        original=read(B/'pgd/pieces'/f'{b}-5-matched.json.gz')
        diff=max(np.abs(np.asarray(q)-pred[name]).max() for name,q in original.items())
        assert diff<1.e-5
        n+=len(original)
        facts.append(dict(bank=b,selected=cv['chosen'],max_old_prob_diff=diff,train_per_side=192))
    assert n==168
    pd.DataFrame(facts).to_csv(OUT/'verification.csv',index=False)
    for x in replay.itertuples():
        v=a[(a.arm==x.arm)&(a.kind==x.kind)]
        res=[]
        for b in banks:
            sub=v[v.bank==b]
            res.append(np.mean([abs(sub[sub.block==j].C-sub[sub.block==j][x.method]).mean() for j in range(1,7)]))
        assert abs(x.mae-np.mean(res))<1.e-12
    print('Verified six-slot historical selection, 168 archived PGD predictions (max drift)',max(x['max_old_prob_diff'] for x in facts))
    print('Paired samples and aggregation verified. Python, NumPy, SciPy, pandas, sklearn:',sys.version.split()[0],np.__version__,scipy.__version__,pd.__version__,sklearn.__version__)
    print('First, later and complete reports')
    f=pd.read_csv(OUT/'contrasts.csv')
    m=f[(f.k==3)&(f.bank=='ALL')&(f.method.isin(['pgd','wl','aug','combined']))&(f.subset.isin(['both','initial','later']))]
    print(m[['kind','arm','subset','method','mae','estimate','gain','lo','hi']].round(6).to_string(index=False))
    print('Individual counterexamples')
    tab=f[(f.k==3)&(~f.bank.isin(['ALL','omit-PubMed']))&(f.subset=='both')&f.method.isin(['pgd','wl','aug','curve','poolhalf','fd','fixed_blend'])]
    print(tab[tab.gain<=0][['kind','arm','method','bank','gain']].round(6).to_string(index=False))
if __name__=='__main__':audit()
