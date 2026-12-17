"""Three trial splits. All training samples belong to the other two trials of this graph pair."""
from prepare import OUT as B,R as Y,banks,read,dump
import sys,json
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
comp=Y/'paper/comparators'
sys.path.insert(0,str(comp))
import fit
prior=pd.read_csv(comp/'fits.csv').query('k==5').set_index('bank')
hist=json.loads((comp/'mapping.json').read_text())
curves={tuple(hist[int(row[0])]):row[1::3] for row in np.loadtxt(comp/'curves.txt')}
test={b:[] for b in banks}
for b in banks:
    for tag,_,_,pair,fr in read(B/'draws'/(b+'-1.json.gz')):
        test[b].append((tag,np.asarray(pair)))
missing=sorted({(b,z) for b in banks for _,pair in test[b] for z in pair.ravel()}-curves.keys())
source=np.loadtxt(B/'curves.txt',ndmin=2)
assert len(missing)==len(source)
for row in source:curves[missing[int(row[0])]]=row[1::3]
def run(b):
    keys=sorted({z for tag,pair in test[b] for z in pair.ravel()})
    ts=np.stack([curves[b,z] for z in keys])
    mat=fit.normalize(fit.DictVectorizer().fit_transform([fit.wl(k) for k in keys]))
    triples={}
    for tag,pair in test[b]:
        if len(tag.split('-'))!=6:continue
        idx=int(tag.split('-')[-1])
        if idx>=3:triples.setdefault((tag.rsplit('-',1)[0],idx//3),{})[idx%3]=(tag,np.searchsorted(keys,pair))
    lab=np.repeat([1,0],96)
    C=prior.loc[b,'wl_C']
    out={}
    for item in triples.values():
        for i in range(3):
            tag,z=item[i]
            ids=np.concatenate([item[j][1] for j in range(3) if j!=i],axis=1).ravel()
            assert len(ids)==192
            va,inv=np.unique(z,return_inverse=True)
            scale=fit.StandardScaler().fit(ts[ids])
            pt=fit.logistic(scale.transform(ts[ids]),scale.transform(ts[va]),lab)
            # Use the same quadratic WL kernel, with a low-rank factor on unique training inputs.
            tr,jj=np.unique(ids,return_inverse=True)
            gram=(1.+(mat[tr]@mat[tr].T).toarray())**2
            d,u=np.linalg.eigh(gram)
            sel=d>1.e-10
            tx=(u[:,sel]*np.sqrt(d[sel]))[jj.ravel()]
            vx=(1.+(mat[va]@mat[tr].T).toarray())**2@(u[:,sel]/np.sqrt(d[sel]))
            pw=fit.logistic(tx,vx,lab,C)
            out[tag]=[q[inv.reshape(2,48)].tolist() for q in [pt,pw]]
    dump(B/'local'/f'{b}-later.json.gz',out)
    return b,len(out)
if __name__=='__main__':
    with ProcessPoolExecutor(7) as pp:print(list(pp.map(run,banks)))
