"""Prepare all test pairs, restoring frequency-only controls from the exact original protocol."""
from pathlib import Path
import sys,json,gzip,hashlib
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results'/Path(__file__).resolve().parent.name
R=ROOT/'results/direction_refit_20261213'
B=ROOT/'results/p0_bridge_20261213/raw'
T=[ROOT/'results'/('smoothing_'+f+'_20261213') for f in ('second','replication')]
sys.path.insert(0,str(next(R.glob('replay-*/'))))
import forms
banks=['ACM','DBLP','Hetionet','IMDB','LastFM','MovieLens','PubMed']
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def dump(f,data):f.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
def law(d,key):
    v=read(d/'laws'/(key+'.json.gz'))
    n=sum(v.values())
    return forms.cells({tuple(map(int,t.split(','))):c/n for t,c in v.items()})
def mock(d,tag,j,pair,l,r):
    seed=int(hashlib.sha256((d.name+tag+str(j)+'frequency-only').encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed)
    ss=[[],[]]
    for key in pair[0][::8]:
        g=forms.form(tuple(map(int,key.split(','))))
        A,B=l[g],r[g]
        s=sorted(A.keys()|B.keys())
        pr=np.asarray([A.get(k,0)+B.get(k,0) for k in s])
        for row in ss:row.extend(','.join(map(str,s[k])) for k in rng.choice(len(s),8,p=pr/pr.sum()))
    return ss
def prepare():
    for sub in ['draws','pgd/pieces','logs']:(OUT/sub).mkdir(exist_ok=True,parents=True)
    counts=Counter()
    for b in banks:
        o=[]
        for m,d in enumerate(T):
            for block in range(1,7):
                l=law(d,f'{b}-{block}-ref_0')
                for i in range(2):
                    tag=f'{b}-cp-{block}-{i}'
                    good=not (m==1 and tag=='Hetionet-cp-6-1')
                    if good:r=law(d,f'{b}-{block}-cp_{i}')
                    for arm,mode in [('cp','tree8192'),('equal','match8192'),('self','null8192'),('shapes','tree8192')]:
                        if not good and arm!='self':continue
                        for t in range(9):
                            f=d/'access_results'/f'{tag}-{mode}-{t}.json.gz'
                            obj=read(f)
                            me=obj['meta']
                            assert me['status']=='ok' and me['tag']==tag and me['trial']==t and me['mode']==mode
                            pair=obj['pair'];fr=obj['frame']
                            if arm=='shapes':pair=mock(d,tag,t,pair,l,r)
                            assert np.shape(pair)==(2,48) and len(fr['group'])==6 and fr['H']>0
                            o.append([f'{b}-{m}-{block}-{i}-{arm}-{t}',5,0,pair,fr])
                            counts[arm]+=1
        # Include the former P0 held-out inputs as numerical checks only.
        for name,k,t,pair,fr in read(B/'draws'/(b+'-1.json.gz')):
            assert k==5 and t==0
            o.append([name,k,t,pair,fr])
        dump(OUT/'draws'/(b+'-1.json.gz'),o)
        print(b,len(o),flush=True)
    assert counts==dict(cp=1503,equal=1503,self=1512,shapes=1503)
    print(counts)
if __name__=='__main__':prepare()
