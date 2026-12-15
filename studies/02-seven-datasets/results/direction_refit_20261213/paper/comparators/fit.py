"""Cross-fitted model comparison. Inputs consist of history, first common draws and stored PGD probabilities."""
from sample_io import *
from collections import Counter
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.feature_extraction import DictVectorizer
import pandas as pd
from score_local import pgd_log_parts

def wl(key):
    types,edges=decode(key)
    adj=[[] for _ in types]
    for r,i,j in edges:
        adj[i].append((r,j));adj[j].append((r,i))
    tokens=list(types)
    a={}
    for it in range(3):
        for z,val in Counter(tokens).items():a[str((it,z))]=val/len(types)
        if it<2:tokens=[(z,tuple(sorted((r,tokens[j]) for r,j in adj[i]))) for i,z in enumerate(tokens)]
    return a
def logistic(tx,vx,y,C=1.):
    model=LogisticRegression(C=C,solver='lbfgs',max_iter=1500,tol=1e-9)
    return model.fit(tx,y).predict_proba(vx)[:,1]
def wl_fit(kernel,tr,va):
    d,u=np.linalg.eigh(kernel[np.ix_(tr,tr)])
    keep=d>1.e-10
    a=u[:,keep]*np.sqrt(d[keep])
    b=kernel[np.ix_(va,tr)]@(u[:,keep]/np.sqrt(d[keep]))
    return [logistic(a,b,labels[tr],c) for c in (.1,1.,10.)]
def score(probs,g,h):
    return pgd_log_parts((1-probs).ravel(),np.repeat([0,1],48),g)[0].within*h
def fit(b,k,sets,rows,config,logits):
    old=train(b,k)
    idx=np.arange(len(old))
    test=sorted(set(z for _,pair,_ in sets for z in pair.ravel()))
    if not test:return
    keys=np.r_[old,test]
    ts=np.stack([curves[b,z] for z in keys])
    mats=normalize(DictVectorizer().fit_transform([wl(k) for k in keys]))
    gram=(1+(mats@mats[:len(old)].T).toarray())**2
    va=np.arange(len(old),len(keys))
    t=np.empty(384)
    w=np.empty((3,384))
    def tensor(tr,va):
        scale=StandardScaler().fit(ts[tr])
        return logistic(scale.transform(ts[tr]),scale.transform(ts[va]),labels[tr])
    for tr,v in cv:
        t[v]=tensor(tr,v)
        w[:,v]=wl_fit(gram,tr,v)
    wi=np.argmin(-np.log(np.where(labels,w,1-w)+1.e-12).mean(axis=1))
    wlprob=wl_fit(gram,idx,va)[wi]
    cp=tensor(idx,va)
    oof=np.load(out/'cv_replay'/f'{b}-{k}-oof.npy')
    def loss(u):
        p=u*oof+(1-u)*t
        return -np.log(np.where(labels,p,1-p)+1.e-12).sum()-np.log(u*(1-u))
    u=minimize_scalar(loss,bounds=(1.e-5,1.-1.e-5),method='bounded').x
    config.append(dict(bank=b,k=k,wl_C=[.1,1.,10.][wi],pgd_weight=u))
    probs={}
    for f in (D/'pgd/pieces').glob(f'{b}-{k}-*.json.gz'):
        d=json.loads(gzip.decompress(f.read_bytes()))
        assert not set(d)&set(probs)
        probs.update(d)
    for tag,pair,f in sets:
        name=tag+'@'+str(k)
        q=np.asarray(probs[name])
        ii=np.searchsorted(test,pair)
        assert np.array_equal(np.asarray(test)[ii],pair)
        g=np.tile(np.repeat(np.unique(f['group'],return_inverse=True)[1].ravel(),8),2)
        assert len(g)==96
        data=dict(pgd_check=q,curve=cp[ii],aug=u*q+(1-u)*cp[ii],wl=wlprob[ii])
        logits[name]=[data['aug'].tolist(),data['wl'].tolist(),data['curve'].tolist()]
        rows.append(dict(tag=tag,k=k,**{n:score(z,g,f['H']) for n,z in data.items()}))
if __name__=='__main__':
    mapping=json.loads((out/'mapping.json').read_text())
    raw=np.loadtxt(out/'curves.txt')
    assert raw.shape==(len(mapping),121) and np.isfinite(raw).all()
    curves={tuple(mapping[int(row[0])]):row[1::3] for row in raw}
    assert len(curves)==len(mapping)
    rows=[];config=[];logits={}
    for b in banks:
        sets=draws(b)
        for k in scales:fit(b,k,sets[k],rows,config,logits)
        print(b,len(rows),flush=True)
    assert len(rows)==len(logits)==1954
    pd.DataFrame(config).to_csv(out/'fits.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False,float_format='%.17g')
    (out/'probabilities.json.gz').write_bytes(gzip.compress(json.dumps(logits).encode(),mtime=0))
