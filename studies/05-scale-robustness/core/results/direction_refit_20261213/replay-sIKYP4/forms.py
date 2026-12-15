"""Exact layer groups and counts for connected induced typed simple graphlets, k=3..6."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations,combinations
from math import isqrt

E={k:tuple(combinations(range(k),2)) for k in range(3,7)}
@lru_cache(None)
def orders(t):
    e=E[len(t)]
    index={x:i for i,x in enumerate(e)}
    return tuple(tuple(index[tuple(sorted((perm[i],perm[j])))] for i,j in e)
                 for perm in permutations(range(len(t))) if tuple(t[j] for j in perm)==t)
def transform(b,o):
    return sum(((b>>j)&1)<<i for i,j in enumerate(o))
@lru_cache(60000)
def orbit(t,b):
    return tuple(sorted(set(transform(b,o) for o in orders(t))))
@lru_cache(180000)
def form(key):
    n=isqrt(len(key)*2)
    t=key[:n]
    assert n in E and t==tuple(sorted(t)) and len(key)==n*(n+1)//2
    m=defaultdict(int)
    for j,z in enumerate(key[n:]):
        if z:m[z]|=1<<j
    f=tuple(sorted(m))
    assert len(f)>=2
    return f,(t,tuple((r,orbit(t,m[r])[0]) for r in f))
def cells(d):
    h=defaultdict(dict)
    for k,v in d.items():h[form(k)][k]=v
    return dict(h)

@lru_cache(None)
def connected(n,b):
    seen=1
    while True:
        old=seen
        for j,(v,w) in enumerate(E[n]):
            if b>>j&1:
                ends=(1<<v)|(1<<w)
                if seen&ends:seen|=ends
        if seen==old:return seen==(1<<n)-1
@lru_cache(24000)
def u_law(a):
    # Fix the layer with the largest orbit, then complete its legal assignments.
    # The action on its realizations is transitive. Each representative has
    # exactly the same number of completions in any common equivalence class.
    t,layers=a[1]
    n=len(t);e=E[n]
    pats=sorted(((r,orbit(t,b)) for r,b in layers),key=lambda x:-len(x[1]))
    first=pats[0][1][0]
    O=orders(t)
    stab=tuple(o for o in O if transform(first,o)==first)
    col=[0]*len(e);freq=Counter()
    def extend(i,union):
        if i==len(pats):
            if not connected(n,union):return
            word=tuple(col)
            if any(tuple(word[z] for z in o)<word for o in stab):return
            # Each common class has |O|/|Aut| distinct labelled representatives.
            choices={tuple(word[z] for z in o) for o in O}
            k=t+min(choices)
            assert k not in freq
            freq[k]=len(choices)
            return
        r,bits=pats[i]
        for b in (bits if i else [first]):
            if b&union:continue
            for j in range(len(e)):
                if b>>j&1:col[j]=r
            extend(i+1,union|b)
            for j in range(len(e)):
                if b>>j&1:col[j]=0
    extend(0,0)
    total=sum(freq.values())
    assert total>0
    return {k:f/total for k,f in freq.items()}
def install(panel,*others):
    panel.cells=cells;panel.u_law=u_law
    for o in others:o.form=form;o.u_law=u_law
