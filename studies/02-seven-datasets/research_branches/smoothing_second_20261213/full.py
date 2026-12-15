from develop import *
from concurrent.futures import ProcessPoolExecutor
import subprocess,hashlib,shutil
def law(key):
    f=W/'graphs'/f'{key}.txt'
    if '-ref_0' in key:shutil.copyfile(Y/'graphs'/f.name,f)
    run=subprocess.run([B/'access','exact',f,'1','8192'],text=True,capture_output=True,check=True)
    d={}
    for line in run.stdout.splitlines():
        if line.startswith('END '):break
        *z,n=map(int,line.split())
        d[tuple(z)]=n
    dump(W/'laws'/(key+'.json.gz'),{p.code(k):v for k,v in d.items()})
    den=sum(d.values())
    return {k:v/den for k,v in d.items()}
def task(key):
    bank,b=key;P=law(f'{bank}-{b}-ref_0')
    out=[];samples=[]
    for i in [0,1]:
        Q=law(f'{bank}-{b}-cp_{i}')
        assert len(P)>0 and len(Q)>0
        l,r=map(forms.cells,(P,Q))
        common=sorted(l.keys()&r.keys())
        t={a:min(math.fsum(l[a].values()),math.fsum(r[a].values())) for a in common}
        rho=math.fsum(t.values())
        assert rho>0
        def equal(s):
            return {k:t[a]/rho*v/math.fsum(s[a].values()) for a in common for k,v in s[a].items()}
        tag=f'{bank}-cp-{b}-{i}'
        for arm in ['cp','equal','shapes','self']:
            x,y=(equal(l),equal(r)) if arm=='equal' else (P,P if arm=='self' else Q)
            obs,C,base=p.rows(x,y,arm)
            f=p.Allocation([v[:3] for v in obs])
            if arm in ('shapes','self'):assert C<1e-10;C=0.
            if arm=='equal':assert abs(base)<1e-12
            assert C<=f.H+1e-10 and all(len(forms.u_law(o[0]))<=20 for o in obs)
            out.append(dict(tag=tag,arm=arm,bank=bank,block=b,i=i,rho=rho,C=C,H=f.H,B=base))
            for j in range(9):
                if not obs:
                    samples.append([tag,arm,j,None,None,{}])
                    continue
                slots,u=f.designs('sg645-fh-'+arm+'-'+tag if arm in ('self','shapes') else 'sg645-fh-'+tag,j)
                pair,fr=p.access(f,obs,dict(slots)['adaptive'],u)
                z=mixed.single(pair,fr)
                samples.append([tag,arm,j,pair,fr,{k:z[k] for k in ['new','half','direct','pstar','mix_raw']}])
    dump(W/'exact_draws'/f'{bank}-{b}.json.gz',samples)
    return out
if __name__=='__main__':
    for sub in ('laws','exact_draws'):(W/sub).mkdir(exist_ok=True)
    with ProcessPoolExecutor(8,initializer=init) as pool:
        t=sum(pool.map(task,[(bank,b) for bank in banks for b in range(1,7)]),[])
    assert len(t)==336
    pd.DataFrame(t).to_csv(W/'targets.csv',index=False)
    print(len(t))
