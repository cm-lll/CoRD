from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,numpy as np,pandas as pd,json,gzip,hashlib
from pathlib import Path
if __package__:
    from . import scoring,mixed
    D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
else:
    import scoring,mixed
    D=Path(__file__).resolve().parent
def work(src):
    x=json.loads(gzip.decompress(src.read_bytes()))
    return [dict(tag=t,k=k,trial=j,**mixed.estimate(pair,fr)) for t,k,j,pair,fr in x]
def run(workers):
    paths=sorted((D/'draws').glob('*.json.gz'),key=lambda f:-f.stat().st_size)
    assert len(paths)==67
    out=[]
    with ProcessPoolExecutor(workers,initializer=scoring.infer.setup) as pool:
        for future in as_completed([pool.submit(work,p) for p in paths]):
            out+=future.result();print(len(out),flush=True)
    obs=pd.DataFrame(out)
    if __package__:obs.sort_values(['tag','k','trial']).to_csv(D/'predictions.csv.gz',index=False)
    summary(obs)
def summary(obs):
    read=lambda f:pd.read_csv(D/f,float_precision='round_trip',low_memory=False)
    t=read('targets.csv')
    assert t.tag.nunique()*5==len(t)<=554*5 and t[t.k==3].C.abs().max()<1.e-10
    t=t[t.k!=3].merge(pd.DataFrame({'trial':range(9)}),how='cross')
    t=t.merge(obs,on=['tag','trial','k'],how='left',validate='1:1')
    assert (t.sha.isna()==(t.groups==0)).all() and t.loc[t.groups==0,'C'].abs().max()<1e-10
    t=mixed.guard(t)
    fs=['pre_amp','half_new','mix_raw','same_sign','no_share','same_rule','new_equal','prev_weighted','strict9','positive_raw','independent_raw','previous','half_three','prev_three','raw_three','no_wedge_test','no_averaging','symmetric_rb','generated_only','unprotected','averaged','rb_raw','allnine','new','hybrid','old','half','direct','raw_hybrid','dual','dir_only','half_dual','half_cap','general','agree_old','initial','strict','local','half_exact','unshrunk','symmetric']
    t.loc[t.groups==0,fs]=0.
    assert np.isfinite(t[fs]).all().all() and t[fs].values.min()>-1e-10
    assert (t[fs].values<=t.H.to_numpy()[:,None]+1.e-9).all()
    t['scenario']=np.where(t['mode']=='hgen',np.where(t.block>=2026121601,'new_PubMed','archive_'+t.bank),t['mode'])
    t=t.sort_values(['scenario','tag','k','trial']).reset_index(drop=True)
    if __package__:t.to_csv(D/'scores.csv.gz',index=False)
    else:
        r=read('scores.csv.gz')
        for key in ['tag','k','trial','scenario']:assert r[key].equals(t[key])
        np.testing.assert_allclose(r[fs+['C','guard','p_dir','ptest','ptestdir','wp','pa','pb','weight','confidence','pstar','threshold','spread']],t[fs+['C','guard','p_dir','ptest','ptestdir','wp','pa','pb','weight','confidence','pstar','threshold','spread']],rtol=0,atol=1e-10,equal_nan=True)
        print('all scores reproduced')
    print('rows',len(t),'observations',len(obs))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
