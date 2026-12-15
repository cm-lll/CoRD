from pathlib import Path
outdir=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
"""Rebuild the chosen descriptor and final fit independently per (bank, scale)."""
import numpy as np, json, hashlib, gzip,sys
import pandas as pd
from sklearn.preprocessing import StandardScaler
from research_branches.direction_refit_20261213.pgd import D as Y,gin,graph,graphlets,forms,pgd_log_parts
from local_pgd import SLOTS
D=outdir
def run(bank,k,stage):
    dest=D/'local'/f'{bank}-{k}-{stage}'
    if dest.with_suffix('.json.gz').exists():return
    src=Y/'pgd'/'fit'/f'{bank}-{k}.json'
    fit=np.concatenate(json.loads(src.read_bytes())['history'],axis=1)
    cv=Y/'pgd'/'selection'/src.name
    cfg=json.loads(cv.read_bytes())
    assert cfg['history_sha']==hashlib.sha256(src.read_bytes()).hexdigest()
    chosen=max(SLOTS,key=lambda name:np.mean(cfg['cv'][name]))
    assert len(cfg['cv'])==6 and chosen==cfg['chosen']
    rows=[]
    for file in sorted((D/'draws').glob(bank+'-'+stage+'-*.json.gz')):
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
    # Local crossfit for the first budget only. Use historical descriptor map, fit the scaler on two trials.
    data={}
    for tag,pair,fr in rows:
        parts=tag.split('-')
        if len(parts)!=7 or int(parts[-1])>=3:continue
        data.setdefault(tag.rsplit('-',1)[0],{})[int(parts[-1])]=(tag,np.asarray(pair))
    assert len(data)==len(rows)//3
    model=gin.classifier()
    out={};cache={};const=0
    for h,triple in enumerate(data.values()):
        assert set(triple)=={0,1,2}
        allids=np.stack([np.searchsorted(keys,triple[i][1]) for i in range(3)])
        assert allids.shape==(3,2,48)
        for i in range(3):
            tr=allids[[j for j in range(3) if j!=i]].transpose(1,0,2).reshape(2,96)
            vi,inv=np.unique(allids[i],return_inverse=True)
            token=(tr.tobytes(),vi.tobytes())
            if token not in cache:
                raw=x[tr.ravel()]
                cols=np.flatnonzero(np.ptp(raw,axis=0)>0)
                # Same historically selected feature, remove constant columns only.
                if len(cols)>0:
                    norm=StandardScaler().fit(raw[:,cols])
                    model.fit(norm.transform(raw[:,cols]),np.repeat([1,0],96))
                    q=model.predict_proba(norm.transform(x[vi][:,cols]))[:,1].astype(float)
                else:
                    q=np.full(len(vi),.5);const+=1
                assert np.isfinite(q).all()
                cache[token]=q
            out[triple[i][0]]=cache[token][inv.reshape(2,48)].tolist()
        if (h+1)%12==0:print(bank,h+1,len(cache),const,flush=True)
    assert len(out)==len(data)*3
    dest.with_suffix('.json.gz').write_bytes(gzip.compress(json.dumps(out).encode(),mtime=0))
    print('finished',bank,len(out),'constant',const,flush=True)
if __name__=='__main__':
    gin.torch.set_num_threads(1)
    run(sys.argv[1],5,sys.argv[2])
