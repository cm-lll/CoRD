"""Rebuild the chosen descriptor and final fit independently per (bank, scale)."""
import numpy as np, json, hashlib, gzip,sys
import pandas as pd
from sklearn.preprocessing import StandardScaler
from research_branches.direction_refit_20261213.pgd import D as Y,gin,graph,graphlets,forms,pgd_log_parts
from local_pgd import SLOTS
D=Y.parent/'pooled_comparators_20261213'
def run(bank,k,stage):
    dest=D/'pgd'/'pieces'/f'{bank}-{k}-{stage}'
    if dest.with_suffix('.csv').exists():return
    src=Y/'pgd'/'fit'/f'{bank}-{k}.json'
    fit=np.concatenate(json.loads(src.read_bytes())['history'],axis=1)
    cv=Y/'pgd'/'selection'/src.name
    cfg=json.loads(cv.read_bytes())
    assert cfg['history_sha']==hashlib.sha256(src.read_bytes()).hexdigest()
    chosen=max(SLOTS,key=lambda name:np.mean(cfg['cv'][name]))
    assert len(cfg['cv'])==6 and chosen==cfg['chosen']
    rows=[]
    for file in sorted((D/'draws').glob(bank+'-*.json.gz')):
        late=int(file.name.split('-')[-1].split('.')[0])>=2026121601
        if late:continue
        for tag,kk,trial,pair,f in json.loads(gzip.decompress(file.read_bytes())):
            if kk==k and trial==0:rows.append((tag,pair,f))
    schema=gin.schema_for(bank)
    keys=np.unique(np.r_[fit.ravel(),np.asarray([q[1] for q in rows],dtype=str).ravel()])
    ids=np.searchsorted(keys,fit.ravel())
    u=np.unique(ids)
    gs=[graph(z,schema) for z in keys]
    ref=np.load(cv.with_suffix('.npz'))
    assert np.array_equal(keys[u],ref['keys'])
    y=ref['raw']
    if chosen=='graphlet':x=graphlets(keys,gs,u)
    else:
        e=gin.FrozenGINDescriptors([gs[j] for j in u])
        items=[e._graph(g) for g in gs]
        if chosen=='degree':
            x=np.zeros((len(keys),y.shape[1]))
            for j,(t,a,r,_) in enumerate(items):
                for v in range(1+e.nr):
                    edges=a[r==v-1] if v else a
                    deg=np.bincount(edges.ravel(),minlength=len(t))
                    col,n=np.unique((deg*(e.nr+1)+v)*e.nt+t,return_counts=True)
                    keep=col<x.shape[1]
                    x[j,col[keep]]=n[keep]/len(t)
        elif chosen=='gin':x=e._gin(items)
        else:x=np.stack([e._views(*item)[chosen] for item in items])
    np.testing.assert_allclose(x[u],y,atol=1e-8)
    train=x[ids]
    cols=np.flatnonzero(np.ptp(train,axis=0)>0) if train.shape[1]>2000 else np.arange(train.shape[1])
    assert len(cols)==cfg['columns'][chosen]
    model=None
    if len(cols) and np.ptp(train[:,cols],axis=0).any():
        norm=StandardScaler().fit(train[:,cols])
        x=norm.transform(x[:,cols])
        model=gin.classifier()
        model.fit(x[ids],np.repeat([1,0],192))
    cache={};out=[];prob={}
    for tag,pair,f in rows:
        keys0,inv=np.unique(pair,return_inverse=True)
        key=tuple(keys0)
        if key not in cache:
            cache[key]=model.predict_proba(x[np.searchsorted(keys,keys0)])[:,1] if model else np.full(len(key),.5)
        q=cache[key][inv.reshape(2,48)].astype(float)
        group=[forms.form(tuple(map(int,z.split(',')))) for z in np.ravel(pair)]
        ids2={v:j for j,v in enumerate(sorted(set(group)))}
        code=np.array([ids2[z] for z in group])
        assert np.array_equal(code[:48],code[48:])
        js=pgd_log_parts((1-q).ravel(),np.repeat([0,1],48),code)[0].within*f['H']
        out.append(dict(tag=tag,k=k,chosen=chosen,pgd=js))
        prob[tag+'@'+str(k)]=q.tolist()
        if len(out)%40==0:print(bank,k,stage,len(out),len(cache),flush=True)
    dest.with_suffix('.json.gz').write_bytes(gzip.compress(json.dumps(prob).encode(),mtime=0))
    pd.DataFrame(out,columns=['tag','k','chosen','pgd']).to_csv(dest.with_suffix('.csv'),index=False)
    print('done',bank,k,chosen,stage,len(out),len(cache),'constant',model is None,flush=True)
if __name__=='__main__':
    gin.torch.set_num_threads(1)
    for b in sys.argv[1:]:run(b,5,'matched')


