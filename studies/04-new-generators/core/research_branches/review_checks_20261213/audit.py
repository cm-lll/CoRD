"""Post hoc readout controls on archived legal groups. No change of allocation or reference weights."""
from pathlib import Path
import pandas as pd,numpy as np
out=Path(__file__).resolve().parents[2]/'results/review_checks_20261213'
import gzip,csv,json,glob,sys,statistics as st,collections as co, math
sys.path.insert(0,glob.glob('results/direction_refit_20261213/replay-*')[0]);import forms
root='results/pooled_comparators_20261213/'
scores={(r['key'],int(r['trial'])):r for r in csv.DictReader(gzip.open(root+'paired.csv.gz','rt')) if r['kind']=='current' and r['k']=='3'}
draws=co.defaultdict(list)
for file in sorted(glob.glob(root+'draws/*gz')):
 for tag,_,_,pair,fr in json.load(gzip.open(file)):
    base,k=tag.rsplit('-',1);idx=base,int(k)//3*3
    if idx in scores:draws[idx].append((pair,fr))
assert len(draws)==len(scores)
def kl(x,m):return x*math.log(x/m) if x>0 else 0
def run(rr,passed):
 groups={}; a=[]
 for pair,fr in rr:
    for j,pi in enumerate(fr['pi']):
        assert len(pair[0])==48
        s=slice(8*j,8*j+8)
        x=[tuple(map(int,c.split(','))) for c in pair[0][s]]
        y=[tuple(map(int,c.split(','))) for c in pair[1][s]]
        key=forms.form(x[0]);u=forms.u_law(key)
        assert all(t in u for t in x+y)
        v=groups.setdefault(key,[co.Counter(),co.Counter()])
        v[0].update(x);v[1].update(y)
        a.append((key,pi,fr['H']/18))
 H=sum(m for k,p,m in a)
 out=[]
 for uniform,facx,facy in ((0,1,4),(1,1,4),(0,1,1),(0,4,1)):
    v=[];vx=vy=bx=by=bxy=0
    for key,p,m in a:
        u=forms.u_law(key); k=len(u);X,Y=groups[key]; n=sum(X.values()); l=m/H
        for g in u:
            x=X[g]/n;y=Y[g]/n
            z=1/k if uniform else u[g]
            vx+=l*x*(1-x)/(n-1);vy+=l*y*(1-y)/(n-1)
            bx+=l*(x-z)**2;by+=l*(y-z)**2;bxy+=l*(x-z)*(y-z)
            v.append((p,m/(-p*math.log(p)-(1-p)*math.log(1-p)),x,y,z,(X[g]+.5)/(n+k*.5),(Y[g]+.5)/(n+k*.5)))
    vx=max(1e-12,vx);vy=max(1e-12,vy)
    D=F=U=0
    for p,m,x,y,z,fx,fy in v:
        def j(a,b):
            t=p*a+(1-p)*b
            return m*(p*kl(a,t)+(1-p)*kl(b,t))
        D+=j(x,y);F+=j(fx,fy);U+=j(z+bx/(bx+facx*vx)*(x-z),z+by/(by+facy*vy)*(y-z))
    e=max(0,bx+by-2*bxy)
    w=e/(e+4*(vx+vy));c=max(0,min(1,2*bxy/(bx+by+1e-16)));alpha=w+(1-w)*c;d=.5*w*w
    raw=(1-alpha)*U+(alpha-d)*F+d*D
    out.append(raw if passed else min(.05,raw))
 return out+[sum(len(set(forms.u_law(g).values()))>1 for g,_,_ in a)]

data=[]
for key,rr in draws.items():
 r=scores[key];assert len(rr)==3
 x,u,sym,rev,n=run(rr,r['passed']=='True')
 assert abs(float(r['combined'])-x)<1e-12
 data.append(dict(**{k:r[k] for k in ['key','bank','arm','block','trial']},
                  C=float(r['C']),combined=x,uniform=u,sym=sym,rev=rev,nonuniform=n,
                  **{k:float(r[k]) for k in ('poolhalf','fd','pgd','wl','fixed_blend')}))
t=pd.DataFrame(data)
t.to_csv(out/'audit_reports.csv',index=False)
methods=['combined','uniform','sym','rev','poolhalf','fd','pgd','wl','fixed_blend']
s=t.copy()
s[methods]=t[methods].sub(t.C,axis=0).abs()
d=s.groupby(['arm','bank','block'])[['C']+methods].mean().reset_index()
d.to_csv(out/'audit_refs.csv',index=False)
tab=[]
for arm,a in d.groupby('arm'):
 for b,y in [('ALL',a),*a.groupby('bank')]:
    gains=y[methods].values-y[['combined']].values
    n=len(y)//6
    # Retain the reference blocks. Observations and generator fits are not independent repeats.
    idx=np.random.default_rng(56).integers(0,6,size=(20000,n,6))+np.arange(n)[None,:,None]*6
    lo,hi=np.quantile(gains[idx].mean(axis=(1,2)),[.025,.975],axis=0)
    qq=t[(t.arm==arm)&((b=='ALL')|(t.bank==b))]
    for j,k in enumerate(methods):
        tab.append(dict(arm=arm,bank=b,method=k,C=y.C.mean(),mae=y[k].mean(),gain=gains[:,j].mean(),lo=lo[j],hi=hi[j],
        wins=sum(gains[:,j]>1e-12),ties=sum(abs(gains[:,j])<=1e-12),losses=sum(gains[:,j]<-1e-12),reports=len(qq),with_nonuniform=int((qq.nonuniform>0).sum()),
        nonuniform_slots=qq.nonuniform.sum(),total_slots=len(qq)*18))
f=pd.DataFrame(tab)
f.to_csv(out/'ablation.csv',index=False)
print(f[(f.bank=='ALL') & f.method.isin(['uniform','sym','rev','poolhalf'])].round(7).to_string(index=False))
# Fixed-output, multiplicity-preserving pairs against the frequency-only controls.
q=t.groupby(['key','bank'])[['C']+methods].mean().reset_index()
q[['id','arm']]=q.key.str.rsplit('-',n=1,expand=True)
s=q[q.arm=='cp'].merge(q[q.arm=='shapes'],on=['id','bank'],suffixes=('','_null'),validate='1:1')
assert len(s)==167 and (s.C_null==0).all()
s['strength']=pd.cut(s.C,[-1,.005,.01,.05,1],labels=['0-.005','.005-.01','.01-.05','>.05'])
s.to_csv(out/'small_pairs.csv',index=False)
rows=[]
for cat,x in [('ALL',s),*s.groupby('bank'),*s.groupby('strength',observed=True)]:
 for k in methods:
    diff=x[k]-x[k+'_null']
    rows.append(dict(bucket=cat,method=k,n=len(x),C=x.C.mean(),natural=x[k].mean(),control=x[k+'_null'].mean(),mae=abs(x.C-x[k]).mean(),
        higher=int(sum(diff>1e-12)),tied=int(sum(abs(diff)<=1e-12)),lower=int(sum(diff< -1e-12)),frac=(np.sign(np.where(abs(diff)<=1e-12,0.,diff)).mean()+1)/2))
r=pd.DataFrame(rows)
r.to_csv(out/'small_signals.csv',index=False)
print(r[(r.bucket.isin(['ALL','0-.005','.005-.01','.01-.05','>.05'])) & (r.method.isin(['combined','poolhalf','pgd']))].round(6).to_string(index=False))

