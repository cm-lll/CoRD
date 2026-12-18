"""Rebuild the supporting summaries from both frozen replay archives. Offline only."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from io import BytesIO
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = root / "tables"
out.mkdir(exist_ok=True)
for ln in (root/"FROZEN.sha256").read_text().splitlines():
    digest, path = ln.split("  ",1)
    if sha256((root/path).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Frozen file changed: {path}")

def read(which,name):
    filename = "CoRD-frequency-replay" if which=="n" else "CoRD-typedPGD-same-draws"
    prefix = "CoRD-frequency-replay" if which=="n" else "CoRD-typedPGD"
    with ZipFile(root/"frozen"/"archives"/(filename+".zip")) as z:
        content=z.read(prefix+"/expected/"+name)
    return pd.read_csv(BytesIO(content),compression="gzip" if name.endswith(".gz") else None)

def check(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-11)
g=read('t','reports.csv.gz')
sc=read('t','summary.csv')
f=read('n','flat_rows.csv.gz')
d=read('n','reports.csv.gz')
ov=read('n','overall.csv')
flat=read('n','flat.csv')
d=d[(d.n==24576)&d.family.isin(['bcm','cp','rescal','vae','same'])&
    (((d.series=='archive')&d.control.isin(['real','groups','same']))|
     ((d.series=='fresh')&d.control.isin(['align','weak'])))]
index=['series','tag','trial','control']
both=index+['family','bank','block']
j=d.merge(g,on=both,suffixes=('','_pgd'),validate='1:1')
for key in ['J','B','M','C','B_new','C_new','M_new','B_raw','C_adaptive','C_half','C_direct']:
    check(j[key],j[key+'_pgd'])
j=j.merge(f,on=index,validate='1:1')
assert len(j)==len(g)==len(d)==4158
check(j.J,j.B+j.C)
check(j.cordJ,j.B_new+j.C_new)
check(j.cordC,j.C_new)
check(j.pgdJ,j.pgdB+j.pgdC)
check(j.C_raw,j.C_direct)
for method in ['direct','half','adaptive']:
    j['J_'+method]=j.B_raw+j['C_'+method]
j['J_new']=j.cordJ
j['C_pgd']=j.pgdC
j['J_pgd']=j.pgdJ
names=['pgd','direct','half','adaptive','flat','new']
stats=[]; detailed=[]; blocks=[]
for ctl in ('real','align','weak','groups','same'):
    h=j[j.control==ctl]
    assert len(h)==(126 if ctl=='same' else 1008)
    assert h.groupby(['bank','block']).size().eq(3 if ctl=='same' else 24).all()
    assert h.groupby(['bank','tag']).size().eq(3).all()
    assert h.groupby('bank').block.nunique().eq(6).all() and h.bank.nunique()==7
    if ctl in ['weak','align']:check(h.C,h.J)
    for metric in ('C','J'):
        if ctl=='groups' and metric=='J':continue
        typ=dict(control=ctl,target=metric)
        v=h[['bank','family','block','tag']].copy()
        v['true_mean']=h[metric]
        for m in names:v[m]=abs(h[metric+'_'+m]-h[metric])
        cols=['true_mean']+names
        refs=v.groupby(['bank','block'])[cols].mean()
        bank=refs.groupby('bank').mean()
        avg=bank.mean()
        assert len(refs)==42
        row=dict(**typ,n=len(h),**avg.to_dict())
        selected=sc[(sc.control==ctl)&(sc.target==metric)&(sc.comparison=='pgd'+metric)].iloc[0]
        check([avg.true_mean,avg.pgd,avg.new],[selected.true,selected.pgd_err,selected.cord_err])
        primary=(ov.series==h.series.iloc[0])&(ov.panel=='main')&(ov.control==ctl)&(ov.n==24576)&(ov.target==metric)&(ov.subset=='all')
        s=ov[primary].iloc[0]
        for k in ['direct','half','adaptive','new']:check(avg[k],s[k])
        w=flat[(flat.series==h.series.iloc[0])&(flat.panel=='main')&(flat.control==ctl)&(flat.target==metric)].iloc[0]
        check(avg['flat'],w['flat'])
        for m in names[:-1]:
            row['wins_vs_'+m]=int((bank.new<bank[m]).sum())
        stats.append(row)
        for b,r in bank.iterrows():detailed.append(dict(**typ,bank=b,**r.to_dict()))
        for (b,t),r in v.groupby(['bank','family'])[cols].mean().iterrows():
            blocks.append(dict(**typ,bank=b,family=t,**r.to_dict()))
tables={'combined':stats,'by_bank':detailed,'by_setting':blocks}
for nm,tab in tables.items():
    pd.DataFrame(tab).to_csv(out/(nm+'.csv'),index=False,float_format='%.12g')
ov[(ov.series=='archive')&(ov.panel=='main')&(ov.subset=='all')&
   (ov.control=='real')&ov.target.isin(['C','J'])][['n','target','truth','direct','half','adaptive','new']].to_csv(out/'budget.csv',index=False)
print('Checked 4158 reports, 42 reference blocks, 9 shared comparisons. Error unit: bit.')
print(pd.DataFrame(stats)[['control','target','true_mean']+names].round(7).to_string(index=False))
