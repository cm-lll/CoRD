"""Run after verify_tables.py. Render the numerical rows from the two frozen exports."""
from verify_tables import root,read,j,pd,out,check
R=pd.read_csv(root/'reference_stats.csv')
assert R.shape==(42,6) and (R.nodes==192).all()
bankmap={'LastFM':'Last.fm','cp':'TenGAN-CP','bcm':'BCM','rescal':'TenGAN-R','vae':'VGAE'}
def num(x,n=7):
    return f'{x:.{n}f}'.lstrip('0') if x else '0'
def rng(s):
    if min(s)==max(s):return f'{min(s)}'
    return f'{min(s)}--{max(s)}'
def save(k,lines):
    a='\n'.join(lines)+'\n'
    (out/(k+'.tex')).write_text(a)
def row(i,*v):
    return ' & '.join(map(str,[bankmap.get(i,i),*v]))+r'\\'
real=j[j.control=='real'].copy()
ds=R.merge(real.groupby(['bank','block'])[['B','C','rho']].mean().reset_index(),validate='1:1')
ds.to_csv(out/'blocks.csv',index=False)
data=[]
for b,d in ds.groupby('bank'):
    data.append(row(b,rng(d.types),rng(d.relations),rng(d.edges),48,num(d.rho.mean(),3),num(d.B.mean(),5),num(d.C.mean(),5)))
data+= [r'\midrule',row('Mean / total','','','',336,num(ds.rho.mean(),3),num(ds.B.mean(),5),num(ds.C.mean(),5))]
save('data',data)
# Tables 1 and 2 compare the same four methods. Do not include the exact mean in the minimum.
def mark(x,best):
    return r'\textbf{'+num(x)+'}' if x==best else num(x)

def tr(i,d):
    errors=[d[k] for k in ('pgd','direct','half','new')]
    return row(i,num(d['true_mean'],5),*[mark(x,min(errors)) for x in errors])
u=pd.read_csv(out/'by_bank.csv')
u=u[u.control=='real']
l=pd.read_csv(out/'combined.csv')
g=pd.read_csv(out/'by_setting.csv')
g=g[g.control=='real'].groupby(['target','family']).mean(numeric_only=True)
g.to_csv(out/'generator.csv')
for k,col in [('bydata','bank'),('byfamily','family')]:
    a=[]
    for metric in ['C','J']:
        a.extend([r'\midrule',r'\multicolumn{6}{@{}l}{\emph{'+('Alignment contribution $C$' if metric=='C' else 'Total local divergence $J$')+r'}}\\'])
        if col=='bank':
            for i,r in u[u.target==metric].iterrows():a.append(tr(r.bank,r))
            a.extend([r'\midrule',tr('Mean',l[(l.control=='real')&(l.target==metric)].iloc[0])])
        else:
            for f,r in g.loc[metric].iterrows():a.append(tr(f,r))
    save(k,a)
a=[]
for i,name in [('same','Same graph'),('groups','Groups only'),('align','Alignment'),('weak','Weak')]:
    a.append(r'\midrule')
    for _,r in l[l.control==i].iterrows():a.append(tr(name+' $'+r.target+'$',r))
save('controls',a)
ov=read('n','overall.csv')
# Table 3. Changing the group estimator affects J but leaves C unchanged.
s=ov[(ov.panel=='main')&(ov.n==24576)&(ov.control=='real')&(ov.subset=='all')].set_index(['series','target'])
a=[r'\midrule']
for group,align,c,total in [
        ('Empirical','Adaptive smoothing','adaptive','adaptive'),
        ('Empirical','CoRD','new','keepB'),
        ('Corrected','Adaptive smoothing','adaptive','sameB_adaptive'),
        ('Corrected','CoRD','new','new')]:
    vals=[s.loc[(series,t),k] for series in ('archive','fresh') for t,k in [('C',c),('J',total)]]
    a.append(row(group,align,*map(num,vals)))
save('ablation',a)

# Table 4. Use the archived dataset-weighted panel means, including HGEN.
data=['threshold_cp','hgen','gae']
flat=read('n','flat.csv')
val=ov[(ov.n==24576)&(ov.subset=='all')&(ov.control=='real')&(ov.target.isin(['C','J']))&(ov.series=='archive')&ov.panel.isin(data)][['panel','target','rows','truth','direct','half','adaptive','new']]
val=val.merge(flat[(flat.control=='real')&(flat.series=='archive')][['panel','target','flat']],on=['panel','target'],validate='1:1')
val.to_csv(out/'more_outputs.csv',index=False)
panels=[('gae',84),('threshold_cp',167),('hgen',50)]
methods=[('direct','Direct'),('half','Half-count'),('adaptive','Adaptive'),
         ('flat','Joint'),('new','CoRD')]
assert len(val)==6
for panel,count in panels:
    assert (val[val.panel==panel].rows==3*count).all()
cols=[(panel,t) for panel,_ in panels for t in ('C','J')]
errors=val.set_index(['panel','target'])[[k for k,_ in methods]]
a=[r'\midrule']
for k,label in methods:
    a.append(row(label,*[mark(errors.loc[q,k],errors.loc[q].min()) for q in cols]))
save('extra',a)

# Additional numerical checks for Sections 4.3 and 4.4.
weak=j[j.control=='weak']
assert (weak.C>0).all()
print('Weak C, zero scores (typed-PGD, CoRD):',int((weak.pgdC==0).sum()),
      int((weak.cordC==0).sum()),'of',len(weak))
fixed=(real.B_new+real.pgdC-real.J).abs()
ours=(real.cordJ-real.J).abs()
cells=(fixed-ours).groupby([real.bank,real.family]).mean()
check(ours.mean(),s.loc[('archive','J'),'new'])
print('Fixed B, J MAE (typed-PGD C, CoRD C):',fixed.mean(),ours.mean(),
      'lower with CoRD C in',int((cells>0).sum()),'of',len(cells),'settings.')
print('Rebuilt Tables 1–4 and supporting summaries.')
