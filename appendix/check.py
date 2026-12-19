"""Check appendix calculations with derived data only. Run in the extracted package."""
import hashlib,sys,os,re,subprocess,tempfile,csv,gzip,json,argparse
from pathlib import Path
start_dir=Path.cwd()
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path('methods').absolute()))
if not __debug__:raise SystemExit('Run with assertions enabled')
for line in Path('SHA256SUMS').read_text().splitlines():
 h,name=line.split('  ',1)
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
import numpy as np,pandas as pd
import forms,estimator,time_cpu
from medium import truths
from scipy.special import rel_entr
parser=argparse.ArgumentParser()
parser.add_argument('--tex',type=Path)
parser.add_argument('--main-data', type=Path, help='Extracted review archive from the main replay.')
args=parser.parse_args()
def read(f):
 with gzip.open(f) as inp:d=json.load(inp)
 return {tuple(map(int,k.split(','))):v for k,v in d.items()}
def check(x,y):np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-11)
def records(name):return pd.read_csv('observations/'+name+'.csv',float_precision='round_trip')
def expected(name):return pd.read_csv('expected/'+name+'.csv',float_precision='round_trip')
def result(label,data,cols):
 check(np.asarray(data,dtype=float),expected(label)[cols].to_numpy())
 print(label,'OK')
subprocess.run([sys.executable,'-B','methods/mechanistic.py'],check=True)
rng=np.random.default_rng(20261219);tv=[];sims=[]
for row in expected('sampling').itertuples():
 name=row.graph+'.gz'
 with gzip.open('hist/'+name) as f:d=json.load(f)
 with gzip.open('samples/'+name) as f:a=json.load(f)
 assert a.keys()<=d.keys() and sum(a.values())==24576
 keys=sorted(d)
 p=np.array([d[k]/sum(d.values()) for k in keys]);q=np.array([a.get(k,0)/24576 for k in keys])
 v=abs(q-p).sum()/2;check(v,row.tv);tv.append(v)
 draws=abs(rng.multinomial(24576,p,size=999)/24576-p).sum(axis=1)/2
 check(draws.mean(),row.expected);sims.append(draws)
print('A. Mean TV and multinomial reference',np.mean(tv),np.mean(sims),np.quantile(np.mean(sims,axis=0),[.025,.975]))
g=records('main');assert len(g)==1008
g['J_direct']=g.B_raw+g.C_direct;g['J_half']=g.B_raw+g.C_half
differences=expected('paired_diagnostics');sub=expected('subset')
rng=np.random.default_rng(4109690)
for y in ['C','J']:
 methods=['pgd'+y,y+'_direct',y+'_half',y+'_flat','cord'+y]
 means=g[methods].sub(g[y],axis=0).abs().groupby([g.bank,g.block]).mean()
 for lo,hi in [(1,6),(1,3),(4,6),(5,6)]:
  z=means.loc[(slice(None),slice(lo,hi)),:]
  row=z.groupby(level=0).mean().mean()
  b=sub[(sub.target==y)&(sub.refs==f'{lo}-{hi}')]
  check(b.pct,100*(1-row.iloc[-1]/row.iloc[:3]))
  if hi!=6:continue
  groups=list(z.groupby(level=0));res=[]
  for bank,u in groups:
   delta=u.to_numpy()[:,:4]-u.to_numpy()[:,4:]
   res.append(delta[rng.integers(len(u),size=(20000,len(u)))].mean(axis=1))
  triples=[(bank,u,r) for (bank,u),r in zip(groups,res)]+[('mean',z,np.mean(res,axis=0))]
  for bank,u,r in triples:
   test=differences[(differences.ref==lo)&(differences.bank==bank)&(differences.target==y)]
   assert list(test.baseline)==methods[:-1]
   check(test['diff'],u.mean().iloc[:4]-u.mean().iloc[-1])
   check(test[['q025','q975']],np.quantile(r,[.025,.975],axis=0).T)
print('B1 and B2. All subsets and paired ranges verified')
import sensitivity
sensitivity.verify(g, pd.read_csv('expected/sensitivity.csv', keep_default_na=False, float_precision='round_trip'))
if args.main_data:
 import crosscheck
 crosscheck.verify(start_dir / args.main_data, Path.cwd())
def masses(a):
 s=sum(a.values());return forms.cells({k:v/s for k,v in a.items()})
miss=expected('missing').set_index(['tag','n'])
for a in g.drop_duplicates('tag').itertuples():
 x=read(f'hist/{a.bank}-{a.block}-ref_0.gz');y=read(f'hist/{a.tag}.gz')
 check(truths(x,y),[a.B,a.C,a.J])
 x,y=masses(x),masses(y)
 terms=[]
 for k in x.keys()&y.keys():
  r,s=sum(x[k].values()),sum(y[k].values())
  l,v=time_cpu.counts(x[k],y[k])
  c=((r+s)/2)*estimator.llr(l/r,v/s,r/(r+s)).sum()
  terms.append((r,s,c))
 r,s,c=np.array(terms).T;check(c.sum(),a.C)
 for n in [144,1536,6144,24576]:
  u,v=(1-r)**n,(1-s)**n
  check([c@(u+v-u*v),c@(u+v-2*u*v)],miss.loc[(a.tag,n),['missing','one']].to_numpy(dtype=float))
m=miss.groupby('n').mean(numeric_only=True)
print('B. Fraction of mean C missed',100*m.missing/m.C)
d=records('medium_all');assert len(d)==100
screen=records('screen');assert sum(screen.included)==20
acc=[];bigtv=[]
for (bank,k),panel in d.groupby(['bank','k']):
 stem='medium/'+bank+'-'+str(k)+'-'
 h=[read(stem+z+'-exact.json.gz') for z in ('ref','bcm')]
 for col,t in zip('BCJ',truths(*h)):
  check(panel[col].mean(),t)
  check(panel['error'+col],abs(panel[col+'hat']-panel[col]))
 check(panel.accept,49152/(panel.T_ref+panel.T_bcm))
 check(panel.sample_total,panel.sample_s+panel.score_s)
 check(panel.exact_total,panel.exact_s+panel.exact_score_s)
 for i,z in enumerate(('ref','bcm')):
  lim=panel['bound_'+z].iloc[0]
  expected_rate=sum(h[i].values())/lim
  T=panel['T_'+z].sum()
  acc.append([expected_rate,122880/T])
  a=read(stem+z+'-check.json.gz')
  assert a.keys()<=h[i].keys() and sum(a.values())==245760
  l,v=time_cpu.counts(a,h[i])
  tv=abs(l/l.sum()-v/v.sum()).sum()/2
  bigtv.append(tv)
 for a in panel.itertuples():
  x,y=[read(stem+z+f'-{a.trial}.json.gz') for z in ('ref','bcm')]
  assert sum(x.values())==sum(y.values())==24576
  r=estimator.estimate(x,y);check([a.Bhat,a.Chat,a.Jhat],[r['B']['new'],r['obs']['new'],r['J']])
result('acceptance',acc,['expected','observed'])
stress=records('stress').sort_values(['bank','k','source'],ascending=[True,True,False])
check(stress.tv,bigtv);check(stress.expect,np.asarray(acc)[:,0]);check(stress.rate,stress.n/stress['T'])
print('Fresh acceptance and exact prediction',stress.rate.mean(),stress.expect.mean())
u=d.groupby(['bank','k']).agg(accept=('accept','median'),exact=('exact_total','first'),sample=('sample_total','median'),C=('errorC','mean'),J=('errorJ','mean')).reset_index()
c1=[]
for k in sorted(set(u.k))+['all']:
 w=u[u.k==k] if k!='all' else u
 c1.append([len(w),w.accept.median(),w.exact.median(),w['sample'].median(),sum(w.exact>w['sample']),w.C.mean(),w.J.mean()])
result('medium_sizes',c1,['count','accept','exact','sample','wins','MAE_C','MAE_J'])
a=records('timing_cpu');p=records('pgd_timing');assert len(p)==28 and len(a)==560
for j in p.itertuples():
 f=g[(g.bank==j.bank)&(g.i==j.i)].iloc[0]
 check([j.B,j.C,j.J],[f.pgdB,f.pgdC,f.pgdJ])
 x,y=[read(f'samples/{j.bank}-{j.i}-{i}.gz') for i in (0,1)]
 for meth in ('cord','direct','joint','half'):
  c,t=getattr(time_cpu,meth)(x,y)
  suba=a[(a.bank==j.bank)&(a.i==j.i)&(a.method==meth)]
  assert len(suba)==5
  check(suba.C,c);check(suba.J,t)
  if meth=='joint':check([c,t],[f.C_flat,f.J_flat])
q=a.groupby(['bank','i','method']).seconds.median().unstack().join(p.set_index(['bank','i']).seconds.rename('PGD'))
t=q.groupby('bank').median();t.loc['all']=q.median()
result('score_timings',t,list(t.columns))
print('C. Wall times are historical records. The recheck verifies scores and aggregates.')
if args.tex:
 text=(start_dir/args.tex).read_text()
 prefix,app=text.split(r'\begin{appendices}')
 assert len(re.findall(r'\\begin\{table\}',prefix))==4
 blocks=re.findall(r'\\begin\{table\}.*?\\end\{table\}',app,re.S)
 assert len(blocks)==4
 def values(i):
  body=blocks[i].split(r'\midrule',1)[1].split(r'\bottomrule')[0]
  return [l for l in body.splitlines() if '&' in l]
 def digits(line):
  return [float(z) for z in re.findall(r'-?\d*\.\d+',line)]
 def rounded(a,prec):return [float(f'{v:.{p}f}') for v,p in zip(a,prec)]
 assert [len(values(i)) for i in range(4)]==[4,14,7,8]
 for line,sel in zip(values(0),['1-6','1-3','4-6','5-6']):
  part=sub[sub.refs==sel]
  check(digits(line),rounded(part.pct.to_numpy().reshape(2,3).T.ravel(),[2]*6))
 for i,line in enumerate(values(1)):
  y='CJ'[i//7]
  part=differences[(differences.ref==1)&(differences.target==y)&(differences.bank==line.split()[0].replace('Last.fm','LastFM'))]
  check(digits(line),rounded(part[['q025','q975']].to_numpy().ravel()[:6]*1e6,[1]*6))
 for i,line in enumerate(values(2)):
  n,rate,ex,sa,w,c,j=c1[i]
  assert f'{w}/{n}' in line
  check(digits(line),rounded([rate*100,ex,sa,c,j],[1,3,3,6,6]))
 for line,(_,r) in zip(values(3),t.iterrows()):
  check(digits(line),rounded(r[['direct','half','joint','cord','PGD']].to_numpy()*[1000,1000,1000,1000,1],[2]*5))
 print('Tables B1, B2, C1, C2 match the manuscript')
print('All appendix checks passed.')
