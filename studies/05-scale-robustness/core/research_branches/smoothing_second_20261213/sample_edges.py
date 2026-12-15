"""Read only graph edges and frozen code/parameters. No laws or draw archives used."""
from develop import W,p,forms,mixed,banks,init,dump,B as OLD
B=Y=W
from pathlib import Path
from collections import Counter
from time import perf_counter
import os
import numpy as np,subprocess,resource,sys,multiprocessing as mp,hashlib,math
def seed(*args):return int(hashlib.sha256(('sg645'+str(args)).encode()).hexdigest()[:16],16)
def cpu():
    return sum(t for who in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN) for t in resource.getrusage(who)[:2])
def readpart(proc):
    data=[]
    for s in proc.stdout:
        if s.startswith('END '):return data,list(map(int,s.split()[1:]))
        data.append(tuple(map(int,s.split())))
    raise RuntimeError(proc.wait())
def shape(row):
    t=row[0]+(row[1]<<16)
    types=tuple((t>>(4*j))&15 for j in range(5))
    pairs=tuple((m>>10,m&1023) for m in row[2:12] if m)
    return tuple(r for r,_ in pairs),(types,pairs)
def diff(P,Q):
    L=sorted(P.keys()|Q.keys())
    return p.jsvec(*[np.array([d.get(k,0) for k in L])/sum(d.values()) for d in (P,Q)])
def work(job):
    mode,bank,b,i,trial=job
    name=f'{bank}-cp-{b}-{i}'
    selftest=mode=='null8192'
    fname=B/os.environ.get('ACCESS_DIR','access_results')/f'{name}-{mode}-{trial}.json.gz'
    if fname.exists() and os.environ.get('ONE_PAIR')!='1':return
    paths=[Y/'graphs'/f'{bank}-{b}-{s}.txt' for s in ['ref_0',f'cp_{i}']]
    equal=mode=='match8192'
    solver='tree' if equal or selftest or mode.startswith('tree') else mode
    if selftest:paths[1]=paths[0]
    draws=int(mode[4:]) if mode.startswith('tree') else 8192
    if os.environ.get('ONE_PAIR')=='1':
        paths=[Path(q) for q in sys.argv[2:4]]
    t0=perf_counter();c0=cpu()
    ref=[];full=[];procs=[];st=[];pks=[];codes=[]
    for h,file in enumerate(paths):
        proc=subprocess.Popen([W/'access',solver,file,str(seed('frame',name,h,trial)),str(draws)],
            text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        procs.append(proc)
        raw,stats=readpart(proc)
        st.append(stats)
        if mode=='exact':
            assert proc.wait()==0
            tab={k[:-1]:k[-1] for k in raw}
            full.append(tab)
            groups=Counter()
            for k,n in tab.items(): groups[forms.form(k)]+=n
        else:
            groups={shape(row):row[-1] for row in raw}
            assert len(groups)==len(raw)
            codes.append({shape(row):idx for idx,row in enumerate(raw)})
        assert sum(groups.values())==stats[1]
        ref.append(groups)
    P,Q=ref
    B0=diff(P,Q)
    res=dict(mode=mode,bank=bank,block=b,i=i,trial=trial,tag=name,B=B0,frame_ms=1000*(perf_counter()-t0),
             frame_reads=sum(z[1] for z in st),frame_visits=sum(z[0] for z in st),shape_count=len(P)+len(Q))
    if mode=='exact':
        J=diff(*full)
        res.update(J=J,new=J-B0,joint_canon=sum(z[2] for z in st),joint_support=sum(len(g) for g in full),
                   status='exact',visits=res['frame_visits'],reads=res['frame_reads'],tries=0,cpp_kb=max(z[3] for z in st))
        samples={}
    else:
        nx,ny=[sum(side.values()) for side in ref]
        rows=[]
        if equal:
            rho=math.fsum(min(P[a]/nx,Q[a]/ny) for a in sorted(P.keys()&Q.keys()))
            res.update(B=0.,rho=rho)
        for a in sorted(P.keys()&Q.keys()):
            x,y=P[a]/nx,Q[a]/ny
            if equal:x=y=min(x,y)/rho
            if .5*(x+y)-p.js(x,y)>=1e-13 and len(forms.u_law(a))>1: rows.append((a,x,y))
        alloc=p.Allocation(rows)
        if rows:
            selections,_=alloc.designs('sg645-fh-'+name,trial)
            ids=dict(selections)['adaptive']
            wanted=[rows[j][0] for j in ids for _ in range(8)]
            fr=dict(H=alloc.H,pi=alloc.pi[ids].tolist(),group=ids.tolist())
        else: wanted=[];fr={}
        res.update(groups=len(rows),H=alloc.H,allocation_ms=1000*(perf_counter()-t0)-res['frame_ms'])
        pair=[];sums=[]
        for h,proc in enumerate(procs):
            print(len(wanted),seed('indices',name,h,trial),*(codes[h][a] for a in wanted),file=proc.stdin,flush=True)
            raw,stats=readpart(proc)
            assert proc.wait()==0
            sums.append(stats)
            pair.append([p.code(k) for k in raw])
            if not stats[-1]:assert [forms.form(k) for k in raw]==wanted
        res.update(visits=sum(z[0] for z in sums),reads=sum(z[1] for z in sums),tries=sum(z[2] for z in sums),
                  cpp_kb=max(z[3] for z in sums),joint_canon=sum(map(len,pair)),unfilled=sum(z[-1] for z in sums))
        samples=dict(pair=pair,frame=fr)
        t1=perf_counter()
        if not rows:
            res.update(status='empty',new=0.,half=0.,direct=0.)
        elif res['unfilled']:
            res.update(status='missing')
        else:
            z=mixed.single(pair,fr)
            res.update(status='ok',new=z['new'],half=z['half'],direct=z['direct'],unprotected=z['mix_raw'],pstar=z['pstar'])
        res['model_ms']=1000*(perf_counter()-t1)
    res.update(ms=1000*(perf_counter()-t0),cpu_ms=1000*(cpu()-c0),python_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Hash group totals only after stopping the benchmark clock.
    res['group_hash']=hashlib.sha256(repr([sorted(s.items()) for s in ref]).encode()).hexdigest()
    dump(fname,dict(meta=res,**samples))
    return res['status']
if __name__=='__main__':
    (B/'access_results').mkdir(exist_ok=True)
    jobs=[(m,bank,b,i,t) for m in ['tree8192','match8192','null8192'] for bank in banks for b in range(1,7) for i in range(2) for t in range(9)]
    init()
    with mp.get_context('fork').Pool(10,maxtasksperchild=60) as pool:
        for i,status in enumerate(pool.imap_unordered(work,jobs)):
            if i%100==0:print(i,flush=True)
            if status not in ('ok',None):print(status)

