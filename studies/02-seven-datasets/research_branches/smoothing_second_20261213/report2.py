from develop import *
from pooled import runmany
from rule import predict
methods='poolhalf combined Fguard half predecessor first_model combined_raw no_empirical no_share fixed_blend only_orbit fd'.split()
def evaluate(t):
    out=[]; intervals=[]; zeros=[]; pertag=[]
    idx=np.random.default_rng(634).integers(0,6,(20000,7,6))
    assert len(t)==(9+3+1)*84*7
    assert t.groupby(['access','arm','tag','trial','k']).size().eq(1).all()
    for (access,arm,k),v in t.groupby(['access','arm','k']):
        meta=dict(access=access,arm=arm,k=k)
        assert len(v)==756//k
        if arm in ('self','shapes'):
            for label,T in [('ALL',v),*v.groupby('bank')]:
                for m in methods:
                    zeros.append(dict(**meta,bank=label,model=m,n=len(T),mean=T[m].mean(),peak=T[m].max(),over=(T[m]>.05).sum(),at=(T[m]==.05).sum()))
            continue
        s=v.copy()
        for m in methods:s[m+'_err']=abs(s[m]-s.C)
        err=[m+'_err' for m in methods]
        s['cap']=(s.combined_raw>s.combined+1.e-12).astype(int)
        s['locked']=np.where(s.passed,0.,(s.C-.05).clip(lower=0))
        pertag.append(s.groupby(['access','arm','k','bank','block','i','tag'])[['C','combined','poolhalf','cap','locked']+err].mean().reset_index())
        for subset,q in [('all',s),('first',s[s.trial==0]),('seed0',s[s.i==0]),('seed1',s[s.i==1])]:
            df=q.groupby(['bank','block'])[err].mean().sort_index()
            assert len(df)==42 and sorted(q.bank.unique())==banks
            array=df.values.reshape(7,6,len(err))
            trials=array[np.arange(7)[None,:,None],idx].mean(2)
            for b,keep in [('ALL',np.ones(7,bool)),('omit-PubMed',np.array(banks)!='PubMed')]+[(b,np.array(banks)==b) for b in banks]:
                g=q[q.bank.isin(np.array(banks)[keep])]
                tb=trials[:,keep].mean(1)
                out.append(dict(**meta,subset=subset,bank=b,n=len(g),truth=g.C.mean(),estimate=g.combined.mean(),F=g.poolhalf.mean(),
                    gain=g.poolhalf_err.mean()-g.combined_err.mean(),guardcost=g.combined_err.mean()-g.combined_raw_err.mean(),
                    floor=g.locked.mean(),caps=g.cap.sum(),**g[err].mean()))
                for j,m in enumerate(methods):
                    if m=='combined':continue
                    x=tb[:,j]-tb[:,1]
                    delta=df[m+'_err']-df.combined_err
                    red=delta.values.reshape(7,6)[keep].ravel()
                    l,r=np.quantile(x,[.025,.975])
                    intervals.append(dict(**meta,subset=subset,bank=b,against=m,n=len(red),gain=red.mean(),lo=l,hi=r,win=sum(red>1e-13),tie=sum(abs(red)<=1e-13),loss=sum(red< -1e-13)))
    h,z,d=pd.DataFrame(intervals),pd.DataFrame(zeros),pd.DataFrame(out)
    h.to_csv(W/'gains2.csv',index=False);d.to_csv(W/'by_bank2.csv',index=False)
    pd.concat(pertag).to_csv(W/'by_pair2.csv',index=False);z.to_csv(W/'null2.csv',index=False)
    def show(f,cols):print(f[cols.split()].round(7).to_string(index=False))
    show(d.query('access=="sample" and subset=="all" and (bank=="ALL" or (k==3 and bank!="omit-PubMed"))'),'arm k bank truth estimate poolhalf_err combined_err Fguard_err first_model_err guardcost caps')
    show(h.query('access=="sample" and ((bank=="ALL" and ((against=="poolhalf" and (subset=="all" or k==3)) or (subset=="all" and k==3 and against in ["predecessor","first_model","no_empirical","no_share","fixed_blend","half","Fguard"]))) or (bank=="omit-PubMed" and k==3 and subset=="all" and against=="poolhalf"))'),'arm k bank subset against gain lo hi win loss')
    show(z.query('bank=="ALL" and (model=="combined" or (model=="poolhalf" and k==3))'),'access arm k model n mean peak over at')
if __name__=='__main__':
    f=W/'joint.csv'
    if '--replay' in sys.argv or not f.exists():predict(runmany('multi.csv')).to_csv(f,index=False)
    evaluate(pd.read_csv(f,float_precision='round_trip'))
