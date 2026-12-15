"""Apply the frozen probability model and direct frame estimators; truth never enters scoring."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np, sys,json,gzip,time,os,hashlib,math,subprocess,collections,traceback
D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'review_checks_20261213'))
import bench as B, reuse as U
from standalone import pooled,score_trials,init
banks=['PubMed','Hetionet','LastFM','ACM','IMDB','DBLP','MovieLens']
families=['cp','rescal','vae','bcm']
PREFIX='confirmed-arch-dec14'
def save(f,d):
    tmp=f.with_suffix('.temp')
    tmp.write_bytes(gzip.compress(json.dumps(d,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(f)
def load(f):return json.loads(gzip.decompress(f.read_bytes()))
def exact(path):
    pr=subprocess.Popen([B.exe,'exact',path,'1','0'],stdout=subprocess.PIPE,text=True)
    rows,stats=B.readpart(pr)
    assert pr.wait()==0
    return {k[:-1]:k[-1] for k in rows}
def probs(z):
    den=sum(z.values())
    return {k:v/den for k,v in z.items()}
def target(L,R):
    jl,jr=map(probs,(L,R))
    x,y=map(U.totals,(jl,jr))
    j=B.se.diff(jl,jr)
    b=B.se.diff(x,y)
    lp,rp=map(U.byshape,(jl,jr))
    c=cm=rho=0.
    for a in sorted(x.keys()&y.keys()):
        keys=sorted(lp[a].keys()|rp[a].keys())
        wx,wy=x[a],y[a]
        p=np.array([lp[a].get(z,0)/wx for z in keys]);q=np.array([rp[a].get(z,0)/wy for z in keys])
        w=wx/(wx+wy);m=p*w+q*(1-w)
        from scipy.special import rel_entr
        c+=.5*(wx*sum(rel_entr(p,m))+wy*sum(rel_entr(q,m)))/math.log(2)
        rho+=min(wx,wy);cm+=min(wx,wy)*B.p.jsvec(p,q)
    assert abs(j-b-c)<1e-10
    return dict(joint=j,between=b,obs=max(0.,c),matched=cm/rho if rho else None,rho=rho),U.byshape(collections.Counter(jl)+collections.Counter(jr))
def mainjob(job):
    bank,fam,j,i=job
    name=f'{bank}-{fam}-{j}-{i}'
    dest=D/'runs'/(name+'.json.gz')
    if dest.exists():return name
    ref=D.parent/'smoothing_second_20261213'/'graphs'/f'{bank}-{j}-ref_0.txt'
    gen=D/'graphs'/(name+'.txt')
    meta=json.loads((D/'gen'/(name+'.json')).read_text())
    for f,k in [(gen,'sha'),(ref,'ref_hash')]:assert hashlib.sha256(f.read_bytes()).hexdigest()==meta[k]
    L={tuple(map(int,k.split(','))):v for k,v in load(ref.parents[1]/'laws'/(ref.stem+'.json.gz')).items()}
    Q=exact(gen)
    report=dict(meta=meta,ref_sets=sum(L.values()),gen_sets=sum(Q.values()),rows=[])
    if not Q:
        report['status']='undefined';save(dest,report);return name
    target0,law=target(L,Q)
    report.update(status='ok',truth=target0)
    arms=['obs','matched']
    paths=[ref,gen]
    for start in [0,3,6]:
        design=[]
        for t in range(start,start+3):
            design.append([U.frame(f,name,PREFIX,h,t) for h,f in enumerate(paths)])
        frame=[U.byshape(sum(x,collections.Counter())) for x in zip(*design)]
        read=U.tabulate(frame)
        # Generate counterfactual control only after estimating the sampled graph pair.
        rng=np.random.default_rng(B.seed('mixed-control',name,start))
        synthetic=U.tabulate([U.synthetic(side,law,rng) for side in frame])
        row=dict(trial=start,frame=read,control=synthetic)
        for arm in arms:
            if target0[arm] is None:row[arm]=dict(unavailable=True,reason='no true overlap');continue
            trials=[]
            for t in range(start,start+3):
                v,_,_=B.get(paths,name,PREFIX,t,arm=='matched')
                if not v[0]:break
                # The exact same sampled frame must have selected these groups.
                h,l=map(U.totals,design[t-start])
                pair,fr=v
                for slot,pi in enumerate(fr['pi']):
                    k=B.forms.form(tuple(map(int,pair[0][slot*8].split(','))))
                    assert k in h and k in l and abs(pi-(.5 if arm=='matched' else h[k]/(h[k]+l[k])))<1e-12
                trials.append(v)
            if len(trials)<3:
                row[arm]=dict(unavailable=True,reason='empty frame');continue
            z=score_trials(trials)
            t=pooled([(None,None,None,None,a,f,None) for a,f in trials])
            row[arm]=dict(unavailable=False,combined=z['C'],direct=t['fd'],half=z['half'],raw=z['before_guard'],trials=trials)
        report['rows'].append(row)
    save(dest,report)
    return name
def control(job):
    bank,j=job
    r=D.parent/'smoothing_second_20261213'/'graphs'/f'{bank}-{j}-ref_0.txt'
    name=f'{bank}-same-{j}';rows=[]
    for st in [0,3,6]:
        sides=[U.byshape(sum((U.frame(r,name,PREFIX,h,t) for t in range(st,st+3)),collections.Counter())) for h in (0,1)]
        scores=U.tabulate(sides)
        orig=B.rel([r,r],name,PREFIX,st,'cp')
        rows.append(dict(bank=bank,block=j,trial=st,**scores,combined=orig.get('combined'),half=orig.get('poolhalf')))
    save(D/'controls'/(name+'.json.gz'),rows)
    return name
def export(bank,fam):
    rows=[]
    for f in sorted((D/'runs').glob(bank+'-'+fam+'-*.json.gz')):
        item=load(f)
        for row in item['rows']:
            for a in ['obs','matched']:
                if row[a]['unavailable']:continue
                for k,(pair,frame) in enumerate(row[a]['trials']):
                    tag=f"{item['meta']['id']}-{a}-{row['trial']}-{k}"
                    assert len(tag.split('-'))==7
                    rows.append([tag,5,0,pair,frame])
    assert len(list((D/'runs').glob(bank+'-'+fam+'-*.json.gz')))==12
    save(D/'draws'/(bank+'-'+fam+'-1.json.gz'),rows)
    print('bank ready',bank,len(rows),flush=True)
def setup():
    init();B.standalone._setup=True
if __name__=='__main__':
    with ProcessPoolExecutor(16,initializer=setup) as pool:
        jobs=[(b,f,j,i) for f in ('bcm','vae','rescal','cp') for b in banks for j in range(1,7) for i in range(2)]
        ct=collections.Counter(); pending={}
        start=time.time()
        while jobs or pending:
            for job in jobs[:]:
                if not (D/'gen'/('%s-%s-%s-%s.json'%job)).exists():continue
                pending[pool.submit(mainjob,job)]=job;jobs.remove(job)
            for p in list(pending):
                if not p.done():continue
                job=pending.pop(p);b,f,j,i=job
                try:
                    print(p.result(),int(time.time()-start),flush=True)
                    ct[b,f]+=1
                    if ct[b,f]==12:export(b,f)
                except Exception:traceback.print_exc()
            if time.time()-start>5400: raise TimeoutError
            time.sleep(.75)
        print(list(pool.map(control,[(b,j) for b in banks for j in range(1,7)])))
        assert sum(ct.values())==336

