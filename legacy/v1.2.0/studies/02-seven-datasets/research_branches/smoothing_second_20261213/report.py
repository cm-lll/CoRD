from confirm import *
def calc(d,version):
    out=[]; detail=[];null=[]
    rng=np.random.default_rng(634)
    idx=rng.integers(0,6,(20000,7,6))
    err=[k+'_err' for k in METHODS]
    for (a,arm),v in d.groupby(['access','arm']):
        assert len(v)==756
        if arm in ['shapes','self']:
            for b,t in [('ALL',v),*v.groupby('bank')]:
                for k in METHODS:
                    null.append(dict(access=a,arm=arm,bank=b,model=k,N=len(t),mean=t[k].mean(),peak=t[k].max(),over=int((t[k]>.05).sum()),at=int((t[k]==.05).sum()),nzero=int((t[k]==0).sum())))
        for subset,q in [('all',v),('first',v[v.trial==0]),('seed0',v[v.i==0]),('seed1',v[v.i==1])]:
            df=q.groupby(['bank','block'])[err].mean().sort_index()
            assert len(df)==42 and sorted(q.bank.unique())==banks
            array=df.values.reshape(7,6,len(err))
            trials=array[np.arange(7)[None,:,None],idx].mean(2)
            for b,keep in [('ALL',np.ones(7,bool)),('omit-PubMed',np.array(banks)!='PubMed')]+[(b,np.array(banks)==b) for b in banks]:
                t=q[q.bank.isin(np.array(banks)[keep])]
                tb=trials[:,keep].mean(1)
                item=dict(access=a,arm=arm,subset=subset,bank=b,n=len(t),truth=t.C.mean(),estimate=t.improved.mean(),
                    gain=t.half_err.mean()-t.improved_err.mean(),oldgain=t.old_err.mean()-t.improved_err.mean(),guardcost=t.improved_err.mean()-t.raw_err.mean(),caps=t.cap.sum(),**t[err].mean())
                out.append(item)
                for m in ['half','guard_half','old','no_common','equal_penalty','component','raw']:
                    x=tb[:,METHODS.index(m)]-tb[:,METHODS.index('improved')]
                    delta=df[m+'_err']-df.improved_err
                    red=delta.values.reshape(7,6)[keep].ravel()
                    l,r=np.quantile(x,[.025,.975])
                    detail.append(dict(access=a,arm=arm,subset=subset,bank=b,against=m,n=len(red),gain=red.mean(),lo=l,hi=r,win=sum(red>1e-13),tie=sum(abs(red)<=1e-13),loss=sum(red< -1e-13)))
    s,h=pd.DataFrame(out),pd.DataFrame(detail)
    s.to_csv(W/(version+'by_bank.csv'),index=False)
    h.to_csv(W/(version+'gains.csv'),index=False)
    q=pd.DataFrame(null)
    q.to_csv(W/(version+'null.csv'),index=False)
    print(s.query('access=="sample" and arm!="self" and subset=="all"')['arm bank truth estimate half_err old_err improved_err guard_half_err raw_err guardcost caps'.split()].round(6).to_string(index=False))
    print(h.query('access=="sample" and arm!="self" and ((bank=="ALL" and ((subset=="all") or against=="half")) or (bank=="omit-PubMed" and subset=="all" and against=="half"))').round(6).to_string(index=False))
    print(q.query('bank=="ALL" and model in ["improved","half","old"]').round(6).to_string(index=False))
if __name__=='__main__':calc(pd.read_csv(W/'paired.csv'),'')
