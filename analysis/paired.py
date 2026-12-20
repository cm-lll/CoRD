"""Independent checks for the compressed CoRD paper. No graph generation or fitting.
Usage: python -B analysis/paired.py /path/to/CoRD
Requires NumPy and pandas. The default output is stdout. No files are changed.
"""
from itertools import product
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd

def scores():
    root = Path(sys.argv[1])
    with ZipFile(root / 'review/CoRD-review-replay.zip') as z:
        def read(archive, prefix, file):
            blob = z.read('frozen/archives/CoRD-' + archive + '.zip')
            with ZipFile(BytesIO(blob)) as data:
                csv = data.read('CoRD-' + prefix + '/expected/' + file + '.csv.gz')
            return pd.read_csv(BytesIO(csv), compression='gzip', float_precision='round_trip')
        reports = read('frequency-replay', 'frequency-replay', 'reports')
        joint = read('frequency-replay', 'frequency-replay', 'flat_rows')
        pgd = read('typedPGD-same-draws', 'typedPGD', 'reports')
    keys = ['series','tag','trial','control']
    scores = reports[reports.n == 24576].merge(joint, on=keys, validate='1:1')
    scores = scores.merge(pgd[keys+['pgdC','pgdJ']], on=keys, validate='1:1')
    assert len(scores)==4158
    scores['J_new'] = scores.B_new + scores.C_new
    for m in ('direct','half','adaptive'):
        scores['J_'+m] = scores.B_raw + scores['C_'+m]
    np.testing.assert_allclose(scores.B+scores.C,scores.J,rtol=0,atol=1e-12)
    return scores

df = scores()
# Each of 7 datasets has two reference blocks, each retained with all
# its generator settings, outputs and repeated samples. Enumerate every
# ordered bootstrap sample of two blocks with replacement per dataset.
w = np.asarray(list(product([0,1],repeat=14))).reshape(-1,7,2).mean(axis=2)
assert w.shape == (16384,7)

def compare(panel,v,base):
    y = panel[v]
    target = panel[v+'_new']
    other = panel['pgd'+v] if base=='pgd' else panel[v+'_'+base]
    gain = abs(other-y)-abs(target-y)
    means = gain.groupby([panel.bank,panel.block]).mean().unstack()
    d = means.to_numpy()
    assert list(means.columns)==[5,6] and d.shape==(7,2) and np.isfinite(d).all()
    boot = (d[:,0]+w*(d[:,1]-d[:,0])).mean(axis=1)
    assert np.isclose(boot.mean(),gain.mean())
    arr = [abs(other-y).mean(),abs(target-y).mean(),gain.mean(),*np.quantile(boot,[.025,.975])]
    cases = {("real","C"):[1.458,-4.030,6.947], ("real","J"):[5.960,-7.543,19.462],
             ("groups","C"):[29.663,21.529,37.796]}
    case = (panel.control.iloc[0],v)
    if base=="flat" and case in cases:
        np.testing.assert_allclose(np.array(arr[2:])*1e6,cases[case],atol=0.00051,rtol=0)
    print(f'{panel.control.iloc[0]:<8} {v} {base:<9}',*(f'{v*1e6:10.3f}' for v in arr),
          f'   {int((d.mean(axis=1)>0).sum())}/7')

print('References 5-6. Baseline minus CoRD MAE. Units 1e-6 bits.')
print('Descriptive central 95% ranges under reference resampling. No population inference.')
print('flat = Joint, pooled = R0 only, no_exposure = correction for two-sided observations only')
print('panel    v baseline    MAE base   MAE CoRD       gain       p2.5      p97.5     datasets improved')
for c in ('real','groups','weak','align','same'):
    sel = df[(df.control==c)&df.block.isin([5,6])]
    assert len(sel)==(42 if c=='same' else 336)
    for v in (['C','J'] if c=='real' else ['C']):
        for b in (['pgd','direct','half','adaptive','flat'] if v=='J' else
                  (['pgd','direct','half','adaptive','flat','pooled','no_exposure'] if c=='real' else ['flat','pooled'])):
            compare(sel,v,b)

natural = df[df.control=='real']
for v in ['C','J']:
    err=(natural[v]-natural['pgd'+v]).abs()-(natural[v]-natural[v+'_new']).abs()
    d=err.groupby([natural.bank,natural.family]).mean()
    assert len(d)==28
    print('All references,',v,'cells better than typed-PGD:',int((d>0).sum()))
q=natural[natural.block>=5]
gain=(abs(q.C_direct-q.C)-abs(q.C_new-q.C)).groupby(q.bank).mean()
print('Share of net gain in C vs counting attributed to Last.fm',gain['LastFM']/gain.sum())
drop=q[q.bank!='LastFM']
print('Relative gain excluding Last.fm',1-abs(drop.C_new-drop.C).mean()/abs(drop.C_direct-drop.C).mean())
print('Effect of reducing the direct estimate, in 1e-6 bits on references 5-6')
print('Dataset     mean reduction    extra shortfall   net reduction in MAE')
for name,g in q.groupby('bank'):
    reduction=(g.C_direct-g.C_new).mean()
    extra=((g.C-g.C_new).clip(lower=0)-(g.C-g.C_direct).clip(lower=0)).mean()
    assert np.isclose(reduction-2*extra,gain[name])
    print(f'{name:<12} {reduction*1e6:12.3f}  {extra*1e6:14.3f}   {gain[name]*1e6:14.3f}')

print('Alternative expression for the conditional correction on all original reports')
print('panel      n   positive scores (CoRD / R0 / Joint / typed-PGD)  maximum difference from formula')
for c,g in df.groupby('control'):
    d,r0,r1=g.C_raw,g.C_noise,g.C_base
    assert (r1>=-1e-12).all() and (r0+1e-12>=r1).all()
    expected=((d-r0)*(1+(r0-r1)/d.where(d>r0))).fillna(0.).clip(lower=0,upper=1-g.B_new)
    diff=abs(expected-g.C_new).max()
    assert diff<1e-12
    assert ((g.C_new>1e-12)==(g.C_pooled>1e-12)).all()
    print(f'{c:<8} {len(g):4d}', *(f'{(g[m]>1e-12).sum():6d}' for m in ('C_new','C_pooled','C_flat','pgdC')), f'{diff:24.5g}')
print('Positive scores use a 1e-12 numerical tolerance. They are not statistical rejections.')
