import os
"""Rebuild RelScope, count comparators and the shared protection decision from draws only."""
from prepare import *
import pandas as pd,itertools
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(ROOT/'research_branches/smoothing_second_20261213'))
from pooled import pooled,init,exact,mixed,gammaincc
from rule import predict
def data():
    for b in banks:
        rows=read(OUT/'draws'/(b+'-1.json.gz'))
        for key,g in itertools.groupby(rows,lambda row:row[0].rsplit('-',1)[0]):
            if len(key.split('-'))!=5:continue
            group=list(g)
            assert len(group)==9 and [item[0].split('-')[-1] for item in group]==list(map(str,range(9)))
            yield (key,group)
def work(arg):
    key,group=arg
    b,m,j,i,arm=key.split('-')
    raw=[mixed.single(pair,fr)['pstar'] for name,_,_,pair,fr in group]
    out=[]
    for k in [1,3,9]:
        for t in range(0,9,k):
            st=-np.log(np.clip(raw[t:t+k],1.e-200,1.)).sum()
            pv=gammaincc(k,st)
            rr=group[t:t+k]
            h=np.mean([r[4]['H'] for r in rr])
            z=pooled([(None,None,None,None,r[3],r[4],None) for r in rr])
            out.append(dict(key=key,bank=b,cohort=int(m),block=int(j),i=int(i),arm=arm,tag=f'{b}-cp-{j}-{i}',trial=t,k=k,pval=pv,
                      passed=pv<=.05/exact.FAMILY,H=h,old_raw=0.,raw=0.,**z))
    return out
def compute():
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")),initializer=init) as pool:
        s=pd.DataFrame(sum(pool.map(work,data(),chunksize=4),[]))
    s=predict(s)
    assert len(s)==669*13
    s=s[['key','bank','cohort','block','i','arm','tag','trial','k','H','passed','combined','combined_raw','poolhalf','Fguard','fd','fixed_blend','only_orbit']]
    for m,d in enumerate(T):
        a=s[s.cohort==m]
        old=pd.read_csv(d/'joint.csv').query('access=="sample"')
        z=a.merge(old,on=['tag','k','trial','arm'],validate='1:1')
        assert len(z)==len(old)
        for c in ['H','combined','combined_raw','poolhalf','fd','fixed_blend']:
            diff=abs(z[c+'_x']-z[c+'_y']).max()
            assert diff<1.e-12,c
        assert (z.passed_x==z.passed_y).all()
        extra=pd.read_csv(d/'audit.csv').query('arm=="shapes_sample"')
        val=a[(a.k==3)&(a.arm=='shapes')].merge(extra,on=['tag','trial'],validate='1:1')
        assert len(val)==len(extra)
        print(m,len(z),len(val),abs(val.combined-val.C).max())
        assert abs(val.combined-val.C).max()<1.e-12 and abs(val.poolhalf-val.half).max()<1.e-12
    s.to_csv(OUT/'counts.csv',index=False)
if __name__=='__main__':compute()
