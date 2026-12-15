"""Recompute every score first, join census truth only after inference."""
from develop import *
from candidate import score
from concurrent.futures import ProcessPoolExecutor
MODES={'tree8192':'cp','match8192':'equal','null8192':'self'}
METHODS='half old improved guard_half raw old_raw component no_common equal_penalty direct'.split()

def inputs():
    for f in sorted((W/'access_results').glob('*.json.gz')):
        d=read(f)
        m=d['meta']
        assert m['status']=='ok'
        yield 'sample',m['tag'],MODES[m['mode']],m['trial'],d['pair'],d['frame'],m
    for f in sorted((W/'exact_draws').glob('*.json.gz')):
        for row in read(f):
            yield ('fixed',*row)

def work(a):
    access,tag,arm,trial,pair,fr,backup=a
    if pair is None:
        z={k:0. for k in METHODS+['H','amp','beta']}
        z['pstar']=1.
    else:
        z=score(pair,fr)
        for k in ['new','direct','half','pstar']:
            assert abs(backup[k]-z['old' if k=='new' else k])<2e-13,(a[:4],k)
    return dict(access=access,tag=tag,arm=arm,trial=trial,empty=int(pair is None),**z)

def main():
    with ProcessPoolExecutor(10,initializer=init) as pool:
        rows=list(pool.map(work,inputs(),chunksize=14))
    s=pd.DataFrame(rows)
    t=pd.read_csv(W/'targets.csv').rename(columns={'H':'true_H'})
    a=s.merge(t,on=['tag','arm'],validate='many_to_one')
    assert len(a)==len(s)==7*84*9 and a.groupby(['access','arm','tag','trial']).size().eq(1).all()
    assert not a.isna().any().any()
    a['cap']=a.raw>a.improved+1.e-12
    a['ceiling_floor']=np.where(a.pstar>.05/exact.FAMILY,np.maximum(0.,a.C-.05),0.)
    for k in METHODS:a[k+'_err']=abs(a[k]-a.C)
    a.to_csv(W/'paired.csv',index=False)
    print(a.groupby(['access','arm'])['C improved half_err old_err improved_err guard_half_err raw_err cap empty'.split()].mean().round(7).to_string())
if __name__=='__main__': main()
