from pathlib import Path
import sys, json, gzip,math
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
Z=Path(__file__).resolve().parent
W=ROOT/'results'/Z.name
sys.path.insert(0,str(ROOT/'research_branches/p0_bridge_20261213'))
from bridge import Y,B,R,init,banks,p,read,forms,mixed,dump
import wedge,exact
def old():
    for fld in ('access_results','matchraw'):
        for f in sorted((B/fld).glob('*.json.gz')):
            if all(s not in f.name for s in ('-tree8192-','-match8192-','-null8192-')):continue
            t=read(f)
            m=t['meta']
            yield (m['mode'],m['tag'],m['trial'],t)
def features(pair,frame):
    g=list(wedge.cells(pair,frame))
    def mean(fn):
        return sum(n/48*fn(n,pi,u,x/n,y/n,w) for n,pi,u,x,y,w in g)
    s=mean(lambda n,pi,u,x,y,w: (x-y)@w)
    b=mean(lambda n,pi,u,x,y,w: abs((x-y)@w))
    return dict(size=len(g),K=mean(lambda n,pi,u,x,y,w:len(u)),skew=mean(lambda n,pi,u,x,y,w:abs(2*pi-1)),diff=mean(lambda n,pi,u,x,y,w:abs(x-y).sum()/2),
        zero=mean(lambda n,pi,u,x,y,w:(np.sum(x*y)==0)),refdev=mean(lambda n,pi,u,x,y,w:abs(x-u).sum()/2),
        gendev=mean(lambda n,pi,u,x,y,w:abs(y-u).sum()/2),
        u_null=mean(lambda n,pi,u,x,y,w:np.sum(u*u)),
        both=mean(lambda n,pi,u,x,y,w:np.sum((x*y)>0)),homo=mean(lambda n,pi,u,x,y,w:(x.max()==1)),s=s,mixed=b-abs(s))
def run():
    init()
    t=pd.read_csv(B/'raw_paired.csv').set_index(['mode','key','trial'])
    rows=[]
    for mode,key,j,data in old():
        r=data['meta']
        y=0 if mode=='null8192' else t.loc[(mode,key,j),'C']
        a=dict(mode=mode,tag=key,trial=j,C=y,**{k:r[k] for k in ('new','unprotected','direct','half','H','bank','block')})
        a.update(features(data['pair'],data['frame']))
        rows.append(a)
    s=pd.DataFrame(rows)
    s['loss']=abs(s.new-s.C)-abs(s.half-s.C)
    s['cap']=abs(s.new-s.unprotected)>1e-10
    s['down']=s.new<s.half
    s['low']=s.new<s.C
    s['win']=s.loss<0
    s['cost']=abs(s.new-s.C)-abs(s.unprotected-s.C)
    s['cost_half']=abs(s.new-s.C)-abs(s.half.clip(upper=.05)-s.C)
    s.to_csv(W/'diagnosis.csv',index=False)
    for lab,sm in s.groupby('mode'):
        if lab=='null8192':continue
        print(lab)
        cols='C H half unprotected new loss cost win K gendev'.split()
        for g in ['bank',['down','low'],'cap',pd.cut(sm.C,[-.1,.005,.02,.05,.10,1])]:
            t1=sm.groupby(g,observed=True)[cols].mean()
            t1['n']=sm.groupby(g,observed=True).size()
            print(t1.round(5).to_string())
        print('top losses')
        print(sm.groupby('tag')[cols].mean().nlargest(5,'loss').round(4).to_string())
if __name__=='__main__':run()
