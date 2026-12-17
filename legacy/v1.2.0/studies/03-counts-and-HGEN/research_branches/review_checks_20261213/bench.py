"""Timing and transfer from lists. Single-core independent jobs, no archived targets in prediction."""
import os,sys,hashlib,json,gzip,time,resource,random,math,subprocess as sp
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import median
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]
res=root/'results'
out=res/here.name
src=here.parent/'smoothing_second_20261213'
sys.path.insert(0,str(src))
import standalone
import sample_edges as se
from sample_edges import p,forms,readpart,shape,cpu
exe=out/'access'
def clear():
    for module in [forms,p]:
        for f in vars(module).values():
            if hasattr(f,'cache_clear'):f.cache_clear()
def seed(prefix,*args):
    return int(hashlib.sha256((prefix+str(args)).encode()).hexdigest()[:16],16)
def get(paths,name,prefix,t,equal):
    procs=[];groups=[];codes=[]
    for h,file in enumerate(paths):
        pr=sp.Popen([exe,'tree',file,str(seed(prefix,'frame',name,h,t)),'8192'],text=True,stdin=sp.PIPE,stdout=sp.PIPE)
        procs.append(pr)
        tab,stat=readpart(pr)
        d={shape(r):r[-1] for r in tab}
        assert sum(d.values())==8192
        groups.append(d);codes.append({k:i for i,k in enumerate(d)})
    P,Q=groups
    common=sorted(P.keys() & Q.keys())
    rho=math.fsum(min(P[a],Q[a])/8192 for a in common)
    rows=[]
    for a in common:
        x,y=P[a]/8192,Q[a]/8192
        if equal:x=y=min(x,y)/rho
        if .5*(x+y)-p.js(x,y)>=1.e-13 and len(forms.u_law(a))>1:rows.append((a,x,y))
    if not rows:
        for pr in procs:
            print(0,1,file=pr.stdin,flush=True)
            readpart(pr)
            assert pr.wait()==0
        return (None,None),0,0
    alloc=p.Allocation(rows)
    selections,_=alloc.designs(prefix+'-fh-'+name,t)
    ids=dict(selections)['adaptive']
    wanted=[rows[j][0] for j in ids for _ in range(8)]
    fr=dict(H=alloc.H,pi=alloc.pi[ids].tolist(),group=ids.tolist())
    pair=[];attempts=accepted=0
    for h,pr in enumerate(procs):
        print(48,seed(prefix,'indices',name,h,t),*(codes[h][a] for a in wanted),file=pr.stdin,flush=True)
        raw,stats=readpart(pr)
        assert pr.wait()==0 and not stats[-1] and len(raw)==48,(name,t,stats)
        pair.append([p.code(k) for k in raw]);attempts+=stats[2];accepted+=stats[1]
    return (pair,fr),attempts,accepted
def timeit(fn,*args):
    clear()
    t=time.perf_counter();t0=cpu()
    d=fn(*args)
    c=cpu()-t0
    return dict(cpu=c,wall=time.perf_counter()-t,**d)
def rel(paths,name,prefix,t,arm):
    d=[get(paths,name,prefix,j,arm=='equal') for j in range(t,t+3)]
    trials=[r[0] for r in d]
    if any(not x[0] for x in trials):
        return dict(draws=trials,unavailable=True)
    z=standalone.score_trials(trials)
    return dict(combined=z['C'],poolhalf=z['half'],passed=z['passed'],draws=trials,
                proposals=sum(r[1] for r in d),accepted=sum(r[2] for r in d))
def raw(paths,name,t,n):
    # Joint classes for ALL eligible sets. Lossless re-use of repeated raw codes in C++.
    tables=[];counts=[];attempts=0
    for h,file in enumerate(paths):
        pr=sp.Popen([exe,'simple' if n else 'exact',file,str(seed('uniform-grid',name,h,t)),str(n)],stdout=sp.PIPE,text=True)
        tab,stat=readpart(pr)
        assert pr.wait()==0 and (not n or stat[1]==n)
        s=defaultdict(dict)
        for row in tab:s[forms.form(row[:-1])][row[:-1]]=row[-1]
        tables.append(s);counts.append(stat[1]);attempts+=stat[2] if n else 0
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
def archive(fname,z):
    path=out/'runs'/(fname+'.json.gz')
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(z,separators=(',',':')).encode(),mtime=0))
    tmp.replace(path)
def work(job):
    kind,bank,ident,name,paths,prefix=job
    if (out/'runs'/(ident+'.json.gz')).exists():return ident
    o=dict(kind=kind,bank=bank,id=ident,name=name,paths=[str(x.relative_to(root)) for x in paths])
    for arm in (['cp','equal','self'] if kind=='hg' else ['cp','equal']):
        pairs=paths if arm!='self' else [paths[0]]*2
        group=[]
        for t in range(0,9,3):
            a=timeit(rel,pairs,name if arm!='self' else name+'-self',prefix,t,arm)
            if kind=='cp':
                del a['draws']
            group.append(a)
        o[arm]=group
    if kind=='cp':
        lower=max(median(x[metric] for x in o[a]) for a in ('cp','equal') for metric in ('cpu','wall'))
        o['grid']={}
        for n in [1536,6144]+[24576*2**i for i in range(7)]:
            row=[timeit(raw,paths,ident,t,n) for t in range(3)]
            o['grid'][n]=row
            if n>=24576 and min(median(x[s] for x in row) for s in ('cpu','wall'))>lower:break
    o['exact']=timeit(raw,paths,ident,0,0)
    archive(ident,o)
    return ident
def tasks(kind):
    jobs=[]
    if kind=='cp':
        for m,(suffix,pref) in enumerate([('second','sg645'),('replication','sg657')]):
            folder=res/('smoothing_'+suffix+'_20261213')/'graphs'
            for b in se.banks:
                for j in range(1,7):
                    for i in (0,1):
                        if (b,j,i,m)==('Hetionet',6,1,1):continue
                        paths=[folder/f'{b}-{j}-{s}.txt' for s in ('ref_0',f'cp_{i}')]
                        jobs.append((kind,b,f'{b}-{m}-{j}-{i}',f'{b}-cp-{j}-{i}',paths,pref))
        assert len(jobs)==167
    else:
        d=res/'direction_refit_20261213'/'graphs'
        for f in sorted(d.glob('*-hgen-*-*.txt')):
            b=f.name.split('-')[0]
            jobs.append((kind,b,f.stem,f.stem,[d/f'{b}-hgen-ref.txt',f],'hg-validation-13'))
        assert len(jobs)==50,len(jobs)
    random.Random(13937).shuffle(jobs)
    return jobs
def setup():
    import multiprocessing as mp
    os.sched_setaffinity(0,{cpus[(mp.current_process()._identity[0]-1)%len(cpus)]})
    standalone.init();standalone._setup=True
if __name__=='__main__':
    cpus=list(map(int,sys.argv[2].split(',')))
    jobs=tasks(sys.argv[1])
    if len(sys.argv)>3:jobs=jobs[:int(sys.argv[3])]
    with ProcessPoolExecutor(len(cpus),initializer=setup) as pool:
        for j,tag in enumerate(pool.map(work,jobs)):print(j,tag,flush=True)

