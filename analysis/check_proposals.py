"""Post hoc reviewer diagnostic on CoRD v2.3.0. No parameter selection."""
import os,sys,math,io,zipfile
import numpy as np,pandas as pd
from pathlib import Path
from functools import lru_cache
root=Path(sys.argv[1])
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cord'))
import forms, estimator as e
from scipy.special import digamma
@lru_cache(None)
def gfun(size,a):
    if a==.75:return e.penalties(size)
    k=np.arange(1,size+1,dtype=float)
    term=k*(np.log(k)-digamma(k))
    if a==1.:
        odd=k%2!=0
        term-=np.where(odd,-1,1)*.5*k*(digamma((k+1)/2)-digamma(k/2))
    else:
        j=math.log1p(a)
        for i in range(1,min(size,128)+1):
            term[i-1]-=i*((-1)**i)*j
            j=a**i/i-j
    return np.r_[0.,term]
def new_scores(x,y):
    A=e.estimate(x,y)
    N,n1,n2,rows=e.group_data(x,y)
    B=A['B']['new']
    data=dict(defaultC=A['obs']['new'],defaultB=B,defaultJ=A['J'],lam=A['obs']['weight'],
              guardB=0 if A['B']['raw']<=A['B']['noise'] else B)
    for name,a in [('half',.50),('one',1.)]:
        h=gfun(2*N,a)
        base=((h[n1]+h[n2]-h[n1+n2]).sum()-(n1/N*(n2/(n1+n2))).sum())/(2*N*e.LN2)
        b=e.combine(A['B']['raw'],A['B']['noise'],base)['new']
        data[name+'B']=b
        data[name+'J']=b+min(1.-b,max(0.,A['obs']['raw']-A['obs']['weight']*A['obs']['noise']-(1.-A['obs']['weight'])*A['obs']['base']))
    l,r,n,m=rows.T
    mass=(n+m)/(2*N)
    pi=n/(n+m)
    raw=mass*e.llr(l/n,r/m,pi)
    risk=e.null_cost(l,r,n,m,pi,mass)
    support=(l*r>0)+np.abs(n-m)/(n+m)*e.missing(l,r,n,m)
    idx=[];i=0
    X,Y=forms.cells(x),forms.cells(y)
    for k in sorted(X.keys()&Y.keys()):
        nk=len(X[k].keys() | Y[k].keys())
        if nk>1:
            idx.append(i)
            i+=nk
    assert i==len(l)
    if i:
        D,R,Z=[np.add.reduceat(t,idx) for t in (raw,risk,risk*support)]
        w=np.divide(R,D,out=np.ones_like(D),where=D>R)
        adj=D-w*R-(1-w)*Z
        data['groupC']=np.clip(adj.sum(),0,1-B)
        data['clipEachC']=np.clip(np.maximum(adj,0).sum(),0,1-B)
        data['noise_equal']=risk[(l*r==0)&(n==m)].sum()
    else:
        data.update(groupC=0.,clipEachC=0.,noise_equal=0.)
    data['groupJ']=data['groupC']+B
    data['clipEachJ']=data['clipEachC']+B
    return data
def main():
    fq=Path(sys.argv[2])
    d=pd.read_csv(fq)
    d=d[d.n==24576].copy()
    d['J_new']=d.B_new+d.C_new
    metrics=['B','C','M','B_new','C_new','M_new','J','J_new','rho']
    primary=d.query("control=='real' and series=='archive' and family in ['cp','rescal','bcm','vae']")
    assert len(primary)==1008
    for split,b in [('all',primary),('56',primary[primary.block>=5])]:
        scores=b.groupby(['bank','family'])[metrics].mean()
        print(split, scores.groupby(level=1).mean().round(6).to_string())
        scores.to_csv('profiles_'+split+'.csv')
    print('Profiles for IMDB, DBLP and PubMed')
    print(primary[primary.bank.isin(['DBLP','IMDB','PubMed'])].groupby(['bank','family'])[metrics].mean().round(6).to_string())
    other=d.query("control=='real' and series=='archive' and family in ['hgen','threshold_cp','gae']")
    other.groupby(['bank','family'])[metrics].mean().to_csv('profiles_extra.csv')
    out=[]
    for b in sorted(primary.bank.unique()):
        base=Path(sys.argv[3])
        rec=pd.read_csv(base/(b+'.csv'))
        with np.load(base/(b+'.npz')) as a:
            keys=[tuple(map(int,x.split(','))) for x in a['keys']]
            ptr=a['ptr']; idx=a['idx']; z=a['counts'].sum(axis=0)
            for i,row in enumerate(rec.itertuples()):
                area=slice(*ptr[i:i+2])
                x,y=[{keys[j]:int(v) for j,v in zip(idx[area],r) if v} for r in z[:,area]]
                out.append(dict(tag=row.tag,control=row.control,trial=row.trial,series=row.series,**new_scores(x,y)))
    keys=['tag','trial','control','series']
    v=pd.DataFrame(out).merge(d,on=keys,validate='one_to_one')
    assert len(v)==4158
    np.testing.assert_allclose(v.defaultC,v.C_new,atol=1e-12)
    np.testing.assert_allclose(v.defaultJ,v.J_new,atol=1e-12)
    v.to_csv('sensitivity_records.csv',index=False)
    print('nonzero differences in guarded B:',sum(abs(v.guardB-v.defaultB)>1e-13))
    for h in [v,v[v.block>=5]]:
        report={}
        for col in ['defaultC','groupC','clipEachC','defaultJ','groupJ','clipEachJ','halfJ','oneJ','defaultB','halfB','oneB']:
            report[col]=((h[col]-h[col[-1]]).abs()*1e6).groupby(h.control).mean()
        delta=((h.defaultC-h.C).abs()-(h.groupC-h.C).abs()).groupby([h.control,h.bank]).mean()
        z=pd.DataFrame(report)
        z['groupC_leads']=(delta>0).groupby(level=0).sum()
        print('Rows',len(h))
        print(z.round(3).to_string())
    print('singleton positive B under equal counts')
    for n in [1,2,3,4,5,6,8,10,12,16,20,32,144,24576]:
        g=e.penalties(2*n)
        base=(2*g[n]-g[2*n]-.5)/(2*n*e.LN2)
        print(n,base,e.combine(0.,0.,base)['new'])
if __name__=='__main__':main()
