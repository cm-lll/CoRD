"""Post hoc check. Recreate the exact first-stage raw uniform draws and retain their joint classes."""
from bench import *
import pandas as pd
from collections import Counter
import gzip,json
def tabulate(tables):
    counts=[24576,24576]
    n=24576
    attempts=0
    P,Q=tables
    z=eq=hf=ef=rho=0.
    for a in sorted(P.keys() & Q.keys()):
        L,R=P[a],Q[a];l=sum(L.values());r=sum(R.values())
        x=l/counts[0];y=r/counts[1];w=min(x,y);rho+=w
        keys=L.keys()|R.keys()
        if len(keys)==1 and (not n or l==r):continue
        k=len(forms.u_law(a)) if n else 0
        def val(h):
            A=l+h*k;B=r+h*k
            def term(u,v):
                a1=x*u;b1=y*v
                d=(a1+b1)/(x+y);m=(u+v)/2
                return (.5*((a1*math.log2(u/d) if u else 0.)+(b1*math.log2(v/d) if v else 0.)),
                 .5*w*((u*math.log2(u/m) if u else 0.)+(v*math.log2(v/m) if v else 0.)))
            z1=z2=0.
            for key in keys:
                v1,v2=term((L.get(key,0)+h)/A,(R.get(key,0)+h)/B)
                z1+=v1;z2+=v2
            if h and k>len(keys):
                v1,v2=term(h/A,h/B);z1+=(k-len(keys))*v1;z2+=(k-len(keys))*v2
            return z1,z2
        a1,a2=val(0.);z+=a1;eq+=a2
        if n:
            a1,a2=val(.5);hf+=a1;ef+=a2
    return dict(cp=z,equal=eq/rho if rho else None,cp_half=hf if n else None,equal_half=ef/rho if n and rho else None,rho=rho,
                accepted=sum(counts),proposals=attempts)

def frame(path,name,prefix,h,j):
    q=sp.Popen([exe,'simple',path,str(seed(prefix,'frame',name,h,j)),'8192'],stdout=sp.PIPE,text=True)
    tab,stat=readpart(q);assert q.wait()==0 and stat[1]==8192
    return Counter({r[:-1]:r[-1] for r in tab})
def byshape(counter):
    groups=defaultdict(dict)
    for k,v in counter.items():groups[forms.form(k)][k]=v
    return groups
def totals(counter):
    c=Counter()
    for k,v in counter.items():c[forms.form(k)]+=v
    return c
def pooled_laws(files):
    prob=Counter()
    for f in files:
        dic=json.loads(gzip.decompress((f.parents[1]/'laws'/(f.stem+'.json.gz')).read_bytes()))
        den=sum(dic.values())
        for z,w in dic.items():prob[tuple(map(int,z.split(',')))]+=w/den
    return byshape(prob)
def synthetic(s,prob,rng):
    # Keep sampled group counts and replace only the arrangements.
    result=defaultdict(dict)
    for g,vals in s.items():
        n=sum(vals.values());d=prob[g];p=np.array(list(d.values()))
        freq=rng.multinomial(n,p/p.sum())
        result[g]={k:int(v) for k,v in zip(d,freq) if v}
    return result
def check(job):
    kind,b,ident,name,paths,prefix=job
    rec=json.loads(gzip.decompress((out/'runs'/(ident+'.json.gz')).read_bytes()))
    rows=[];ncheck=0
    for trial in range(0,9,3):
        tables=[]
        t0=cpu()
        clear()
        for j in range(trial,trial+3):
            tables.append([frame(f,name,prefix,h,j) for h,f in enumerate(paths)])
        sides=[byshape(sum(u,Counter())) for u in zip(*tables)]
        z=tabulate(sides);duration=cpu()-t0
        if kind=='cp':
            for j,u in enumerate(tables):
                ref=paths[0].parents[1]/'access_results'/f'{name}-tree8192-{trial+j}.json.gz'
                meta=json.loads(gzip.decompress(ref.read_bytes()))['meta']
                h=hashlib.sha256(repr([sorted(totals(c).items()) for c in u]).encode()).hexdigest()
                assert h==meta['group_hash'],(name,j,h,meta['group_hash'])
                ncheck+=1
        for arm in ['cp','equal','self','shapes']:
            if arm=='shapes' and kind=='hg':continue
            if arm in ('cp','equal'):
                d=z;target=rec['exact'][arm];cost=duration
            elif arm=='self':
                # In CP, self frame uses the same left stream and right seed, both on the reference.
                tag=name if kind=='cp' else name+'-self'
                left=sides[0] if kind=='cp' else byshape(sum((frame(paths[0],tag,prefix,0,j) for j in range(trial,trial+3)),Counter()))
                right=byshape(sum((frame(paths[0],tag,prefix,1,j) for j in range(trial,trial+3)),Counter()))
                d=tabulate([left,right]);target=0.;cost=None
            else:
                law=pooled_laws(paths)
                rng=np.random.default_rng(seed('pooled-frame-control',ident,trial))
                d=tabulate([synthetic(s,law,rng) for s in sides]);target=0.;cost=None
            key='equal' if arm=='equal' else 'cp'
            rows.append(dict(tag=ident,kind=kind,bank=b,block=ident.split('-')[2],trial=trial,arm=arm,truth=target,
                    direct=d[key],half=d[key+'_half'],cpu=cost,hash_checks=ncheck))
    return rows
if __name__=='__main__':
    import bench
    bench.cpus=list(range(4,16))
    with ProcessPoolExecutor(12,initializer=setup) as pool:
        rows=sum(pool.map(check,tasks('cp')+tasks('hg')),[])
    x=pd.DataFrame(rows)
    x.to_csv(out/'frame_pairs.csv',index=False)
    assert len(x)==167*12+50*9 and not x[['truth','direct','half']].isna().any().any()
    for method in ['direct','half']:
        x[method+'_mae']=abs(x[method]-x.truth)
    cols=['truth','direct','half','direct_mae','half_mae','cpu']
    tab=x.groupby(['kind','arm','bank','block'])[cols].mean().groupby(['kind','arm','bank']).mean()
    tab=pd.concat([tab,tab.groupby(['kind','arm']).mean().assign(bank='ALL').set_index('bank',append=True)])
    tab.to_csv(out/'frame.csv')
    print(tab.round(7).to_string())
    s=x.query('kind=="cp" and arm=="cp"').merge(x.query('kind=="cp" and arm=="shapes"'),on=['tag','trial'],suffixes=('','_null')).groupby('tag')[['truth','direct','half','direct_null','half_null']].mean()
    for x in [s,s[s.truth<=.005]]:
        print(len(x),[(k,int(sum(x[k]>x[k+'_null'])),int(sum(x[k]==x[k+'_null']))) for k in ['direct','half']])

