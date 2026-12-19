from pathlib import Path
import sys,os,json,gzip
import numpy as np
import pandas as pd
f=Path(sys.argv[1])
sys.path.insert(0,str(f/'methods'))
sys.path.append(str(Path(sys.argv[2])))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cord'))
import estimator as e, time_cpu as t, model
def read(id):
    with gzip.open(f/'medium'/(id+'.json.gz')) as g:
        return model.flat(json.load(g))
def main():
    pairs=pd.read_csv(f/'expected/medium_pairs.csv')
    out=[]
    for row in pairs.itertuples():
        stem=f'{row.bank}-{row.k}-'
        tru=model.exact(read(stem+'ref-exact'),read(stem+'bcm-exact'))
        np.testing.assert_allclose([tru['J'],tru['obs']],[row.J,row.C],atol=1e-12)
        for i in range(5):
            x,y=[read(stem+str(p)+'-'+str(i)) for p in ['ref','bcm']]
            assert sum(x.values())==sum(y.values())==24576
            a=model.estimate(x,y)['obs']
            b={'direct':t.direct(x,y),'half':t.half(x,y),'joint':t.joint(x,y),'cord':t.cord(x,y)}
            np.testing.assert_allclose([a['direct'],a['half']],[b['direct'][0],b['half'][0]],atol=1e-12)
            b['adaptive']=a['adaptive'],a['adaptive']+a['bhat']
            for key,(c,j) in b.items():
                out.append(dict(bank=row.bank,k=row.k,trial=i,faster=row.faster,method=key,C=tru['obs'],J=tru['J'],Chat=c,Jhat=j,errC=abs(c-tru['obs']),errJ=abs(j-tru['J'])))
    d=pd.DataFrame(out)
    d.to_csv('medium.csv',index=False)
    err=d.groupby(['bank','k','faster','method'])[['errC','errJ']].mean().unstack()
    np.testing.assert_allclose(err[[('errC','cord'),('errJ','cord')]].values,pairs.sort_values(['bank','k'])[['MAE_C','MAE_J']].values,atol=1e-12)
    for s in [err,err[err.index.get_level_values('faster')],err.groupby(level=0).mean()]:
        print('pairs',len(s))
        print((s.mean().unstack()*1e6).round(4).to_string())
        for key in ['errC','errJ']:
            print(key,'wins by cord',s[key].gt(s[key].cord+1e-13,axis=0).sum().to_dict())
    print('means by dataset times 1e6')
    print((err.groupby(level=0).mean()*1e6).round(2).to_string())
if __name__=='__main__':main()
