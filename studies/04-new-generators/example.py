"""A CPU implementation for two compatible graphs. Uses only aggregate counts for JS."""
import sys,subprocess,tempfile,os
from pathlib import Path
from verify import compute
import json
def counts(exe,graph,n,seed):
    d={}
    txt=subprocess.check_output([exe,'simple' if n else 'exact',graph,str(seed),str(n)],text=True,timeout=300)
    for row in txt.splitlines():
        if row.startswith('END '):break
        *key,count=map(int,row.split());d[tuple(key)]=count
    if not d:raise ValueError('No eligible set')
    if n:assert sum(d.values())==n
    return d
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('ref');ap.add_argument('gen');ap.add_argument('--draws',type=int,default=24576)
    a=ap.parse_args(); assert a.draws>=0
    for f in [a.ref,a.gen]:
        lines=[list(map(int,q.split())) for q in Path(f).read_text().splitlines()]
        n,m=lines[0]
        assert n==len(lines[1]) and m==len(lines)-2 and 5<=n<=192
        assert all(0<=q<=7 for q in lines[1])
        assert all(0<=i<j<n and 1<=r<=10 for i,j,r in lines[2:])
        assert len(set((i,j) for i,j,r in lines[2:]))==m
        assert len(set(r for i,j,r in lines[2:]))>=2
    with tempfile.TemporaryDirectory() as td:
        exe=Path(td)/'count'
        subprocess.run(['g++','-std=c++17','-O3',str(Path(__file__).with_name('access.cpp')),'-o',str(exe)],check=True)
        p,q=counts(exe,a.ref,a.draws,172121),counts(exe,a.gen,a.draws,272121)
        for t in [False,True] if a.draws else [False]:
            j,b,c,k,rho=compute(p,q,t)
            print('smoothed' if t else 'empirical' if a.draws else 'census',dict(J=j,B=b,C=c,matched=k,overlap=rho))

