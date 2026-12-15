"""Check charge identity, resampled null, and stand-alone scores independently of the CSV export."""
from standalone import score_trials
from develop import *
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import hashlib
from scipy.special import rel_entr
def get(key):
    freq=read(W/'laws'/(key+'.json.gz'))
    n=sum(freq.values())
    return {tuple(map(int,k.split(','))):v/n for k,v in freq.items()}
def JS(x,y):
    keys=sorted(x.keys()|y.keys())
    a,b=[np.array([d.get(k,0.) for k in keys]) for d in (x,y)]
    return (rel_entr(a,(a+b)/2).sum()+rel_entr(b,(a+b)/2).sum())/(2*np.log(2))

def test(job):
    b,j,i=job;name=f'{b}-cp-{j}-{i}'
    X=get(f'{b}-{j}-ref_0');Y=get(f'{b}-{j}-cp_{i}')
    l,r=forms.cells(X),forms.cells(Y)
    L,R=[{k:sum(a.values()) for k,a in d.items()} for d in (l,r)]
    t={k:min(L[k],R[k]) for k in sorted(L.keys()&R.keys())}
    re=sum(t.values())
    a1,a2=[{g:t[k]/re*f/y[k] for k in t for g,f in m[k].items()} for m,y in [(l,L),(r,R)]]
    natural=JS(X,Y)-JS(L,R);cond=JS(a1,a2)
    # Same raw group frame as natural, but identical pooled conditional law under both labels.
    def get_null(pair,fr,trial):
        seed=int(hashlib.sha256((W.name+name+str(trial)+'frequency-only').encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(seed)
        samples=[[],[]]
        for key in pair[0][::8]:
            g=forms.form(tuple(map(int,key.split(','))))
            A,B=l[g],r[g]
            s=sorted(A.keys()|B.keys())
            pr=np.asarray([A.get(k,0)+B.get(k,0) for k in s])
            for row in samples:
                row.extend(p.code(s[k]) for k in rng.choice(len(s),8,p=pr/pr.sum()))
        return samples,fr
    out=[]
    for arm,m in [('cp','tree8192'),('equal','match8192'),('shapes_sample','tree8192')]:
        for start in [0,3,6]:
            inputs=[]
            for trial in range(start,start+3):
                obj=read(W/'access_results'/f'{name}-{m}-{trial}.json.gz')
                pair,fr=obj['pair'],obj['frame']
                if arm=='shapes_sample':pair,fr=get_null(pair,fr,trial)
                inputs.append((pair,fr))
            out.append(dict(bank=b,tag=name,arm=arm,trial=start,truth={'cp':natural,'equal':cond,'shapes_sample':0.}[arm],**score_trials(inputs)))
    return out
def main():
    with ProcessPoolExecutor(8) as pool:
        T=pd.DataFrame(sum(pool.map(test,[(b,j,i) for b in banks for j in range(1,7) for i in range(2)]),[]))
    t=pd.read_csv(W/'joint.csv').query('access=="sample" and k==3 and arm!="self"')
    q=T.merge(t,on=['tag','arm','trial'],validate='1:1')
    assert len(q)==504
    for u,v in [('truth','C_y'),('C_x','combined'),('half_x','poolhalf')]:
        e=(q[u]-q[v]).abs().max()
        print(u,v,e)
        assert e<1e-12
    T.to_csv(W/'audit.csv',index=False)
    t=T.query('arm=="shapes_sample"')
    print('Shapes sampled',len(t),t.C.mean(),t.C.max(),(t.C>.05).sum())
if __name__=='__main__':main()
