"""Conditional comparator, matched to the initial streams. Stop on a failed round."""
from stream import *
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'/'research_branches'/'review_checks_20261213'))
import bench as B
import math
def draw(b,t,equal):
    name=b+'-bcm'
    P=[];codes=[];ps=[]
    try:
        for h,a in enumerate(['ref','bcm']):
            pr=sp.Popen([D/'access','tree',path(b,a),str(seed(PFX,'frame',name,h,t)),'8192'],text=True,stdin=sp.PIPE,stdout=sp.PIPE)
            ps.append(pr)
            try:tab,st=B.readpart(pr)
            except RuntimeError:
                if pr.wait()==4:return None,dict(status='frame limit',trial=t)
                raise
            z={B.shape(row):row[-1] for row in tab}
            assert sum(z.values())==8192
            P.append(z);codes.append({a:i for i,a in enumerate(z)})
        x,y=P
        common=sorted(x.keys()&y.keys())
        rho=math.fsum(min(x[g],y[g])/8192 for g in common)
        rows=[]
        for g in common:
            r,s=x[g]/8192,y[g]/8192
            if equal:r=s=min(r,s)/rho
            if .5*(r+s)-B.p.js(r,s)>=1e-13 and len(B.forms.u_law(g))>1:rows.append((g,r,s))
        if not rows:
            for pr in ps:
                print(0,1,file=pr.stdin,flush=True);B.readpart(pr);assert pr.wait()==0
            return None,dict(status='no informative group',trial=t)
        alloc=B.p.Allocation(rows)
        selections,_=alloc.designs(PFX+'-fh-'+name,t)
        ids=dict(selections)['adaptive']
        wanted=[rows[j][0] for j in ids for _ in range(8)]
        fr=dict(H=alloc.H,pi=alloc.pi[ids].tolist(),group=ids.tolist())
        pair=[];sts=[]
        for h,pr in enumerate(ps):
            print(48,seed(PFX,'indices',name,h,t),*(codes[h][a] for a in wanted),file=pr.stdin,flush=True)
            raw,st=B.readpart(pr);sts.append(st)
            assert pr.wait()==0
            if st[-1]:return None,dict(status='conditional limit',trial=t,stats=sts)
            assert len(raw)==48
            pair.append([B.p.code(k) for k in raw])
        return [pair,fr],dict(status='ok',trial=t,stats=sts)
    finally:
        for pr in ps:
            if pr.poll() is None:pr.terminate();pr.wait()
def setup():B.standalone.init();B.standalone._setup=True
def task(job):
    b,e,r=job
    dest=D/'conditional'/f'{b}-{e}-{r}.json.gz'
    if dest.exists():return str(dest)
    B.clear();start=cpu();w=time.monotonic();info=[];pairs=[]
    for t in range(3*r,3*r+3):
        row,extra=draw(b,t,e);info.append(extra)
        if row is None:break
        pairs.append(row)
    q=B.standalone.score_trials(pairs) if len(pairs)==3 else {}
    dt=cpu()-start
    z=dict(bank=b,matched=e,rep=r,info=info,status=info[-1]['status'],cpu=dt,wall=time.monotonic()-w,scores=q,pairs=pairs)
    save(dest,z)
    return b,e,r,z['status'],round(dt,2)
if __name__=='__main__':
    with ProcessPoolExecutor(10,initializer=setup) as pool:
        for n,r in enumerate(as_completed([pool.submit(task,(b,e,j)) for b in sorted(banks,key=lambda x:x!='Hetionet') for j in range(5) for e in range(2)])):
            print(n,r.result(),flush=True)
    print('OK')

