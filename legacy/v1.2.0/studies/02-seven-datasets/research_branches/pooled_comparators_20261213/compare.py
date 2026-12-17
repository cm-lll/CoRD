"""Frozen comparison code, with no access to evaluation truths."""
from prepare import OUT as B,R as Y,banks,read,dump
import json,os,subprocess,time,sys
import numpy as np,pandas as pd
comp=Y/'paper/comparators'
sys.path.insert(0,str(comp))
import fit
from sample_io import decode
old=json.loads((comp/'mapping.json').read_text())
nr={old[int(z[0])][0]:int(z[2]) for z in (line.split() for line in (comp/'tensor.txt').read_text().splitlines())}
fit.curves={tuple(old[int(row[0])]):row[1::3] for row in np.loadtxt(comp/'curves.txt')}
test={b:[] for b in banks}
for f in sorted((B/'draws').glob('*.json.gz')):
    for tag,k,j,pair,fr in read(f):
        assert k==5 and j==0
        test[tag.split('-')[0]].append((tag,np.asarray(pair),fr))
missing=sorted({(b,z) for b in banks for _,pair,_ in test[b] for z in pair.ravel()}-fit.curves.keys())
print('Missing tensor curves',len(missing),flush=True)
if missing:
    with open(B/'tensor.txt','w') as f:
        for j,(b,z) in enumerate(missing):
            types,ed=decode(z)
            print(j,len(types),nr[b],len(ed),*(i for e in ed for i in e),file=f)
    if not (B/'curves.txt').exists():
        subprocess.run([comp/'explicit',B/'tensor.txt',B/'curves.partial'],check=True,env=dict(os.environ,OMP_NUM_THREADS='8'))
        (B/'curves.partial').rename(B/'curves.txt')
    z=np.loadtxt(B/'curves.txt',ndmin=2)
    assert z.shape==(len(missing),121) and np.isfinite(z).all()
    for row in z:fit.curves[missing[int(row[0])]]=row[1::3]
fit.D=B
rows=[];config=[];logits={}
for b in banks:
    assert len(test[b])==(861 if b=='Hetionet' else 888)
    f=B/'pgd/pieces'/(b+'-5-matched.json.gz')
    for _ in range(900):
        if f.with_suffix('').with_suffix('.csv').exists() and f.exists():break
        time.sleep(1)
    assert f.exists(),f
    fit.fit(b,5,test[b],rows,config,logits)
    print(config[-1],flush=True)
cfg=pd.DataFrame(config)
cfg.to_csv(B/'fits.csv',index=False)
prior=pd.read_csv(comp/'fits.csv').query('k==5').set_index('bank')
for c in ['wl_C','pgd_weight']:
    np.testing.assert_allclose(cfg[c],prior.loc[cfg.bank,c],atol=1e-6)
assert len(logits)==len(rows)==6189
df=pd.DataFrame(rows).rename(columns={'pgd_check':'pgd'})
df.to_csv(B/'classifiers.csv',index=False)
dump(B/'probabilities.json.gz',logits)
old=pd.read_csv(Y.parent/'p0_bridge_20261213/raw/classifiers.csv')
t=df.merge(old,on='tag',validate='1:1')
assert len(t)==168
for c in ['pgd','aug','wl','curve']:
    diff=abs(t[c+'_x']-t[c+'_y']).max()
    print('old score check',c,diff)
    assert diff<1.e-5
