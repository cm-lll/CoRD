"""Generate sufficient statistics from edge lists. No edge lists are needed in the anonymous replay."""
from measure import *
from collections import Counter
def rep(d):
    return {','.join(map(str,k)):int(v) for k,v in d.items() if v}
def getref(b,j):
    return D/'orig'/f'{b}-{j}-ref_0.txt'
def ex(job):
    b,j=job;f=getref(b,j)
    save(D/'hist'/(f.stem+'.gz'),rep(exact(f)))
    tag=f'{b}-same-{j}'
    payload=[]
    for st in (0,3,6):
        payload.append([rep(sum([U.frame(f,tag,PREFIX,h,t) for t in range(st,st+3)],Counter())) for h in [0,1]])
    save(D/'hist'/(tag+'.gz'),payload)
def sample(f):
    meta=load(f)['meta'];name=meta['id']
    gen=D/'graphs'/(name+'.txt');ref=getref(meta['bank'],meta['block'])
    assert hashlib.sha256(ref.read_bytes()).hexdigest()==meta['ref_hash']
    out=[rep(exact(gen))]
    for st in (0,3,6):
        out.append([rep(sum([U.frame(path,name,PREFIX,h,t) for t in range(st,st+3)],Counter())) for h,path in enumerate([ref,gen])])
    save(D/'hist'/(name+'.gz'),out)
    return name
if __name__=='__main__':
    (D/'hist').mkdir(exist_ok=True)
    with ProcessPoolExecutor(12,initializer=setup) as pool:
        print(len(list(pool.map(ex,[(b,j) for b in banks for j in range(1,7)]))))
        for j,s in enumerate(pool.map(sample,sorted((D/'runs').glob('*.json.gz')))):
            if j%40==19:print(j,s,flush=True)
        assert j==419
    print('PASS')

