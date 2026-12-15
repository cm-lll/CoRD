"""Partition local JS into F, layer-shape tuple given F, and alignment given shapes.
Standalone command: python alignment.py paired_input.txt ./wedge
The C++ program emits rooted words, not canonical unrooted graphlets.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations,permutations
from math import log2,fsum
from pathlib import Path
import sys,json,subprocess
EDGES=tuple(combinations(range(5),2))
INDEX={a:i for i,a in enumerate(EDGES)}
ORDER=tuple(permutations(range(5)))
def reindex(p):
    return tuple(INDEX[tuple(sorted((p[i],p[j])))] for i,j in EDGES)
@lru_cache(maxsize=1024)
def fixed_order(types):
    s=tuple(sorted(types))
    return tuple(reindex(o) for o in ORDER if tuple(types[j] for j in o)==s)
@lru_cache(maxsize=262144)
def layer(t,bitset):
    # Vertex hues are retained, all nodes including isolates occur in each layer.
    return min(sum(((bitset>>j)&1)<<i for i,j in enumerate(o)) for o in fixed_order(t))
@lru_cache(maxsize=524288)
def shape(key):
    t=key[:5]
    masks=defaultdict(int)
    for i,z in enumerate(key[5:]):
        if z:masks[z]|=1<<i
    f=tuple(sorted(masks))
    assert len(f)>=2
    return f,(tuple(sorted(t)),tuple((r,layer(t,masks[r])) for r in f))
def rooted(word):
    x=[(word>>(4*i))&15 for i in range(15)]
    # order of vertices: center, arms, and the two completions
    return tuple(x[i] for i in (14,13,12,8,4,11,10,7,3,9,6,2,5,1,0))
def js(a,b):
    return .5*((a*log2(2*a/(a+b)) if a else 0)+(b*log2(2*b/(a+b)) if b else 0))
def parts(data):
    # Require a separate row for every class in either K or the common rooted lift.
    pair=defaultdict(lambda:[0.,0.]);fam=defaultdict(lambda:[0.,0.])
    Joint=defaultdict(float);Coarse=defaultdict(float)
    for k,p,q in data:
        f,a=shape(k)
        for agg,key in [(pair,(f,a)),(fam,f)]:
            agg[key][0]+=p;agg[key][1]+=q
        Joint[f]+=js(p,q)
    for (f,a),v in pair.items():Coarse[f]+=js(*v)
    per=[]
    for f,(p,q) in sorted(fam.items()):
        B=js(p,q);D=Coarse[f]-B;C=Joint[f]-Coarse[f]
        assert min(C,D,B)>-1e-10
        per.append(dict(layers=','.join(str(x-1) for x in f),real=p,generated=q,J=Joint[f],B=B,shape=D,alignment=C))
    total={k:fsum(v[k] for v in per) for k in ['real','generated','J','B','shape','alignment']}
    assert max(abs(total[x]-1) for x in ['real','generated'])<1.e-9
    return total,per
def graphs(stream,binary):
    lines=subprocess.check_output([str(Path(binary).resolve()),'words'],input=stream).decode().splitlines()
    js0,b=map(float,lines[0].split()[2:4])
    total,per=parts((rooted(int(w)),float(x),float(y)) for w,x,y in (l.split() for l in lines[1:]))
    assert abs(total['J']-js0)+abs(total['B']-b)<1e-9
    return total,per
if __name__=='__main__':
    total,per=graphs(Path(sys.argv[1]).read_bytes(),sys.argv[2])
    print(json.dumps(dict(total=total,groups=sorted(per,key=lambda a:-a['alignment'])),indent=2))
