"""Evaluate a frozen predictor on sorted unique feature vectors, with agreement checks."""
from predict import *
from pathlib import Path
from time import perf_counter
gin.torch.set_num_threads(1)
def load(f):return json.loads(gzip.decompress(f.read_bytes()))
def run_check():
    data=np.load(D/'pubmed_input.npz')
    keys,x,ids=data['keys'],data['x'],data['ids']
    skeys,inv=np.unique(x,axis=0,return_inverse=True)
    inv=inv.ravel()
    model=gin.classifier()
    model.fit(x[ids],np.repeat([1,0],192))
    now=perf_counter()
    print('Feature vocabulary',x.shape,skeys.shape,flush=True)
    pr=np.concatenate([model.predict_proba(skeys[i:i+80])[:,1] for i in range(0,len(skeys),80)])[inv].astype(float)
    archive=load(Y.parent/'p0_bridge_20261213/raw/pgd/pieces/PubMed-5-matched.json.gz')
    rows=load(D/'draws/PubMed-1.json.gz')
    total=[];out={};audit=[]
    for i,(name,k,t,pair,f) in enumerate(rows):
        arr=np.asarray(pair)
        q=pr[np.searchsorted(keys,arr)]
        tag=name+'@5'
        if tag in archive:
            audit.append((tag,'P0',float(abs(q-np.asarray(archive[tag])).max())))
        out[tag]=q.tolist()
        H=f['H']
        js=H*np.clip(1+np.log2(np.clip(np.r_[q[0],1-q[1]],1.e-10,1)).mean(),0.,1.)
        total.append(dict(tag=name,k=5,chosen='graphlet',pgd=js))
    assert len(audit)==24
    print('P0 drift',max(a[-1] for a in audit),perf_counter()-now,flush=True)
    # For each bank-ordered series of 36 draws audit one from each of both cohorts, all controls.
    for i in [0,11,22,33,432,443,454,465]:
        name,k,t,pair,f=rows[i]
        k0,idx=np.unique(pair,return_inverse=True)
        xx=x[np.searchsorted(keys,k0)]
        q=model.predict_proba(xx)[:,1][idx.reshape(2,48)].astype(float)
        audit.append((name+'@5','new',float(abs(q-np.asarray(out[name+'@5'])).max())))
    d=pd.DataFrame(audit,columns=['tag','source','max_probability_drift'])
    d.to_csv(D/'fast_check.csv',index=False)
    print('max drift on all checks',d.max_probability_drift.max(),flush=True)
    assert d.max_probability_drift.max()<1.e-5
    dest=D/'pgd/pieces/PubMed-5-matched'
    if not dest.with_suffix('.csv').exists():
        dest.with_suffix('.json.gz').write_bytes(gzip.compress(json.dumps(out).encode(),mtime=0))
        pd.DataFrame(total).to_csv(dest.with_suffix('.csv'),index=False)
if __name__=='__main__':run_check()
