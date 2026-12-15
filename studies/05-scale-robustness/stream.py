"""Time the frozen retained estimators from both edge lists. No target in the sampler."""
import sys, time,resource, json,gzip,hashlib,os,subprocess as sp
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from sources import banks,D
from verify import compute,flat
import forms
PFX='scalability-14-202612'
def seed(prefix,*args):return int(hashlib.sha256((prefix+str(args)).encode()).hexdigest()[:16],16)
def path(b,a):
    return D/'graphs'/f'{b}-{a}.txt'
def save(f,data):
    f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_suffix('.tmp')
    t.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0));t.replace(f)
def load(f):return json.loads(gzip.decompress(f.read_bytes()))
def cpu():
    return sum(t for who in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN) for t in resource.getrusage(who)[:2])
def clean():
    for x in vars(forms).values():
        if hasattr(x,'cache_clear'):x.cache_clear()
def convert(tab):return {','.join(map(str,k)):v for k,v in tab.items()}
def count(exe,graph,n,token):
    s=sp.check_output([exe,'simple',graph,str(token),str(n)],text=True).splitlines()
    st=list(map(int,s[-1].split()[1:]))
    assert s[-1].startswith('END ') and len(st)==4
    t={}
    for l in s[:-1]:
        *key,c=map(int,l.split());t[tuple(key)]=c
    assert sum(t.values())==st[1]
    return t,st
def job(h):
    b,a,rep=h
    dst=D/'retained'/f'{b}-{a}-{rep}.json.gz'
    if dst.exists():return str(dst)
    n=(16 if rep==5 else 1)*8192
    name=f'{b}-{a}'
    files=[path(b,'ref'),path(b,a)]
    clean();start=cpu();w=time.monotonic()
    tabs=[Counter(),Counter()];stats=[]
    for t in range(rep*3,rep*3+3):
        for side,f in enumerate(files):
            z,st=count(D/'access',f,n,seed(PFX,'frame',name,side,t))
            tabs[side].update(z);stats.append(st)
    ok=all(k[1]==n for k in stats)
    vals={}
    if ok:
        for gamma,prefix in [(0,'direct'),(.5,'half')]:
            j,bg,c,mc,rho=compute(*tabs,gamma)
            if not gamma:vals.update(J=j,B=bg,rho=rho)
            vals[prefix]=c;vals[prefix+'_match']=mc
    cost=cpu()-start;wall=time.monotonic()-w
    s=dict(bank=b,arm=a,rep=rep,n=n*3,ok=ok,stats=stats,attempts=sum(t[2] for t in stats),max_worker_kib=max(t[-1] for t in stats),cpu=cost,wall=wall,**vals)
    save(dst,dict(report=s,tables=[convert(t) for t in tabs]))
    return (b,a,rep,ok,round(cost,3),s['attempts'])
def jobs():
    for r in range(6):
        for b in banks:
            for a in ('bcm','perm','ref'):
                if a!='ref' or r<5:yield b,a,r
        if r<5:
            for n in (32,320,3200,32000):yield f'cycle{n}','bcm',r
if __name__=='__main__':
    with ProcessPoolExecutor(9) as pool:
        for n,j in enumerate(as_completed([pool.submit(job,h) for h in jobs()])):print(n,j.result(),flush=True)
    print('OK')

