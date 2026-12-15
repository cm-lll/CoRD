import json, gzip, sys
from pathlib import Path
from itertools import combinations
import numpy as np
from sklearn.model_selection import StratifiedKFold
out=Path(__file__).resolve().parent
D=out.parents[1]
banks=['ACM','DBLP','Hetionet','IMDB','LastFM','MovieLens','PubMed']
scales=[5,4,6,456]
labels=np.repeat([1,0],192)
cv=list(StratifiedKFold(n_splits=4, shuffle=True, random_state=0).split(labels,labels))
def train(b,k):
    F=np.concatenate(json.loads((D/'pgd/fit'/f'{b}-{k}.json').read_bytes())['history'],axis=1)
    assert F.shape==(2,192)
    return F.ravel()
def draws(b):
    z={k:[] for k in scales}
    for p in sorted((D/'draws').glob(b+'-*.json.gz')):
        for tag,k,t,pair,frame in json.loads(gzip.decompress(p.read_bytes())):
            if t==0:z[k].append((tag,np.array(pair),frame))
    return z
def decode(key):
    a=tuple(map(int,key.split(',')))
    n=int((2*len(a))**.5)
    assert n*(n+1)==2*len(a)
    return a[:n],[(r-1,i,j) for r,(i,j) in zip(a[n:],combinations(range(n),2)) if r]
