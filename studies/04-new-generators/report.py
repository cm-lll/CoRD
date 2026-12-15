"""Replay the matched, within-reference comparisons from archived scores and PGD probabilities.
Python 3.9+, numpy, pandas. Does not use GPUs, networks or the training software.
"""
from pathlib import Path
import hashlib,sys,json,gzip
import numpy as np
import pandas as pd
home=Path(__file__).resolve().parent
D=home if (home/'runs').exists() else home.parents[1]/'results'/home.name
out=Path(sys.argv[1]) if len(sys.argv)>1 else D
out.mkdir(exist_ok=True,parents=True)
pre='--preview' in sys.argv
def save(df,name):df.to_csv(out/(name+'.csv'),index=False,float_format='%.13g')
def load(f):return json.loads(gzip.decompress(f.read_bytes()))
def pgds(y,code):
    score=[];corr=[];Hs=[]
    assert len(y['trials'])==3
    for i,(pair,fr) in enumerate(y['trials']):
        key=code+'-'+str(i);q=np.array(pred.pop(key))
        assert q.shape==(2,48) and np.isfinite(q).all() and np.all((q>=0)&(q<=1))
        H=fr['H'];Hs.append(H)
        score.append(H*(1+np.log2(np.clip(np.r_[q[0],1-q[1]],1e-10,1)).mean()))
        pi=np.repeat(fr['pi'],8);a=pi*q/(pi*q+(1-pi)*(1-q))
        h=-pi*np.log2(pi)-(1-pi)*np.log2(1-pi)
        corr.append(H*(1+((pi*np.log2(np.clip(a[0],1e-10,1))+(1-pi)*np.log2(np.clip(1-a[1],1e-10,1)))/h).mean()))
    return np.clip(np.mean(score),0,np.mean(Hs)),np.clip(np.mean(corr),0,np.mean(Hs))
pred={}
for f in sorted((D/'local').glob('*-5-*.json.gz')):
    if pre:break
    p=load(f);assert not set(pred)&set(p);pred.update(p)
print('PGD trials',len(pred))
rows=[];net=[];selfs=[]
for f in sorted((D/'controls').glob('*.gz')):selfs.extend(load(f))
ctrl=pd.DataFrame(selfs);assert len(ctrl)==126
save(ctrl,'same_reports')
print('self',ctrl[['combined','half','cp','cp_half','equal','equal_half']].agg(['mean','max']).to_string())
for f in sorted((D/'runs').glob('*.json.gz')):
    d=load(f);m=d['meta'];tag=m['id']
    if (D/'graphs').exists():assert m['sha']==hashlib.sha256((D/'graphs'/(tag+'.txt')).read_bytes()).hexdigest()
    if (D/'orig').exists() and list((D/'orig').glob('*.txt')):assert m['ref_hash']==hashlib.sha256((D/'orig'/("%s-%s-ref_0.txt"%(m['bank'],m['block']))).read_bytes()).hexdigest()
    net.append(dict(**m,status=d['status'],ref_sets=d['ref_sets'],gen_sets=d['gen_sets'],**d.get('truth',{})))
    assert d['status']=='ok' and len(d['rows'])==3
    t=d['truth'];assert abs(t['joint']-t['between']-t['obs'])<1e-10
    if m['family'] in ['cp','rescal']:assert m['edges']==m['ref_edges']
    for rep in d['rows']:
        for target,base in [('obs','cp'),('matched','equal')]:
            y=rep[target];assert t[target] is not None
            z={k:m[k] for k in ['id','family','bank','block','i']}
            z.update(trial=rep['trial'],target=target,truth=t[target],J=t['joint'],B=t['between'],rho=t['rho'],available=not y['unavailable'])
            for group,prefix in [('frame',''),('control','null_')]:
                z[prefix+'reuse']=rep[group][base+'_half']
                z[prefix+'unregularized']=rep[group][base]
            if z['available']:
                assert len(y['trials'])==3
                for k in ('combined','half','direct','raw'):z[k]=y[k]
                if not pre:
                    z['pgd'],z['prior']=pgds(y,tag+'-'+target+'-'+str(rep['trial']))
                    if target=='matched':assert abs(z['pgd']-z['prior'])<1e-12
            rows.append(z)
assert not pred
net=pd.DataFrame(net);assert len(net)==net.id.nunique()==420
assert net.groupby(['bank','block']).ref_hash.nunique().eq(1).all() and net.ref_hash.nunique()==42
net['matched_bound']=net.rho*net.matched
assert min(net.obs-net.matched_bound)>=-1e-11 and max(net.obs+net.between)<=1+1e-11
save(net,'networks')
r=pd.DataFrame(rows)
print('rows, available',len(r),int(r.available.sum()))
assert len(r)==2520 and r.available.all() and not r.isna().any().any()
methods=['combined','half','direct','raw','reuse','unregularized']+([] if pre else ['pgd','prior'])
for m in methods:r['mae_'+m]=(r[m]-r.truth).abs()
save(r,'reports')
dims=['family','target','bank','block','i','id']
by=r.groupby(dims,as_index=False).mean(numeric_only=True)
save(by,'outputs')
br=by.drop(columns=['i','id']).groupby(dims[:4],as_index=False).mean(numeric_only=True)
save(br,'references')
bd=br.drop(columns='block').groupby(dims[:3],as_index=False).mean(numeric_only=True)
save(bd,'datasets')
av=bd.drop(columns='bank').groupby(dims[:2],as_index=False).mean(numeric_only=True)
save(av,'summary')
print(av[['family','target','truth','mae_combined','mae_half','mae_direct','mae_reuse','mae_unregularized','null_reuse']+([] if pre else ['mae_pgd'])].round(7).to_string(index=False))
cols=['mae_'+m for m in methods]
# Same draws at every target and on every family. Compare estimators within network, not architectures.
idx=np.random.default_rng(170142).integers(0,6,(20000,7,6))
pairs=[('direct','unregularized'),('half','reuse'),('combined','reuse'),('unregularized','reuse'),('half','combined'),('direct','combined'),('combined','unregularized'),('direct','reuse')]
if not pre:pairs+= [('pgd','combined'),('pgd','reuse'),('prior','combined'),('prior','reuse')]
effects=[]
for (family,target),a in br.groupby(dims[:2]):
    a=a.sort_values(['bank','block']);assert len(a)==42
    u=by[(by.family==family)&(by.target==target)]
    for base,alt in pairs:
        def delta(v):return v['mae_'+base]-v['mae_'+alt]
        g=delta(a).values.reshape(7,6)
        ds=g.mean(1)
        boot=g[np.arange(7)[None,:,None],idx].mean((1,2))
        lo,hi=np.quantile(boot,[.025,.975])
        leave=(ds.sum()-ds)/6
        effects.append(dict(family=family,target=target,baseline=base,alternative=alt,gain=g.mean(),lo=lo,hi=hi,
            datasets_better=sum(ds>1e-12),reference_wins=(g>1e-12).sum(),reference_ties=(abs(g)<=1e-12).sum(),outputs_better=sum(delta(u)>1e-12),
            first=delta(u[u.i==0]).mean(),second=delta(u[u.i==1]).mean(),min_leaveout=min(leave),max_leaveout=max(leave)))
effects=pd.DataFrame(effects);save(effects,'paired')
t=effects[(effects.family!='gae')&(effects.baseline=='pgd')]
assert t[t.alternative=='combined'].datasets_better.sum()==42
assert t[t.alternative=='reuse'].datasets_better.sum()==56
sub=bd[bd.family!='gae']
a=sub[['mae_combined','mae_pgd','mae_half','mae_direct']]
assert list((a.drop(columns='mae_combined').sub(a.mae_combined,axis=0)>0).sum())==[42,48,41]
assert (a.idxmin(axis=1)=='mae_combined').sum()==20
save(sub.groupby('target',as_index=False)[list(a.columns)+['mae_reuse','mae_unregularized']].mean(),'planned_means')
assert t[t.alternative=='reuse'].lo.min()>0
t=by[(by.family!='gae')&(by.target=='obs')]
assert (t.reuse>t.null_reuse).sum()==333
weak=[]
for (f,a),u in by.groupby(['family','target']):
    for label,v in [('<=0.005',u[u.truth<=.005]),('>0.005',u[u.truth>.005]),('all',u)]:
        w=dict(family=f,target=a,range_bits=label,n=len(v),banks=v.bank.nunique())
        for col in ['truth','null_reuse','null_unregularized','reuse','unregularized']+cols:
            w[col]=v[col].mean()
        weak.append(w)
save(pd.DataFrame(weak),'strata')
# Diagnostic for comparability. Fit index i is paired only for CP versus R and VAE versus GAE.
s=[]
for a,b in [('cp','rescal'),('vae','gae')]:
    x=net.set_index(['bank','block','i'])
    p=x[x.family==a];q=x[x.family==b].reindex(p.index)
    assert (p.seed==q.seed).all()
    z=(p[['joint','between','obs','matched']]-q[['joint','between','obs','matched']]).reset_index()
    z['models']=a+'-'+b
    z['opposite_direction']=z.joint*z.obs<0
    s.append(z)
save(pd.concat(s,ignore_index=True),'direction')
# Additional descriptive contrasts. These are exploratory, with no generator selection.
def read_edges(p):
    items=p.read_text().splitlines()
    return {tuple(map(int,row.split())) for row in items[2:] if row.strip()}
if (D/'graphs').exists():
    dup=[]
    for x in net.itertuples():
        a=read_edges(D/'orig'/f'{x.bank}-{x.block}-ref_0.txt');b=read_edges(D/'graphs'/(x.id+'.txt'))
        assert len(a)==x.ref_edges and len(b)==x.edges
        from collections import Counter
        if x.family in ['rescal','cp']:assert Counter(q[-1] for q in a)==Counter(q[-1] for q in b)
        dup.append(dict(id=x.id,shared=len(a&b),jaccard=len(a&b)/len(a|b),changed=len(a^b)))
    dup=pd.DataFrame(dup)
    save(dup,'edge_overlap')
else:
    dup=pd.read_csv(D/'edge_overlap.csv')
    save(dup,'edge_overlap')
ov=net.merge(dup,on='id')
print('overlap')
print(ov.groupby('family').agg({'jaccard':['mean','median'],'changed':['min','median','max']}).round(5))
y=by[by.target=='obs'].set_index(['bank','block','i'])
fields=['J','truth','pgd','combined','half','direct','reuse','unregularized']
xx=y[y.family=='cp'][fields];yy=y[y.family=='rescal'][fields].reindex(xx.index)
zz=pd.concat([xx.add_prefix('cp_'),yy.add_prefix('r_'),xx-yy],axis=1)
deltas=[]
for unit,z in [('seed',zz),('reference',zz.groupby(level=[0,1]).mean())]:
    z=z.copy()
    z['unit']=unit
    z['reverse']=z.J*z.truth<0
    z['tie']=abs(z.truth)<1e-12
    assert not z.tie.any()
    for t in fields[2:]:z[t+'_agrees']=z[t]*z.truth>0
    deltas.append(z.reset_index())
    print('opposite',unit,int(z.reverse.sum()),'all',len(z))
    print(z.groupby('reverse')[[m+'_agrees' for m in fields[2:]]].sum().to_string())
save(pd.concat(deltas,ignore_index=True),'contrasts')

print('OK')

