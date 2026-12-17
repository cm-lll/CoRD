"""Brute force label exchanges on small supports and direct summation on a unit with n=48."""
import itertools,math
import numpy as np
from collections import Counter
from fractions import Fraction
if __package__:from . import exact as e
else:import exact as e

def score(rows,x,direction):
    n=sum(x)
    def L(n):return math.log(math.prod(j+.5 for j in range(n)))
    val=0
    for (m,a,u),b in zip(rows,x):
        y=L(b)-b*math.log(n*u) if direction else L(b)+L(m-b)
        val+=round(32*y)
    return val

def brute(cells,d):
    current=0
    support=Counter({0:1})
    for rows in cells:
        freq=Counter()
        current+=score(rows,[x for m,x,u in rows],d)
        labels=[j for j,(m,x,u) in enumerate(rows) for _ in range(m)]
        for sub in itertools.combinations(labels,len(labels)//2):
            cnt=Counter(sub)
            freq[score(rows,[cnt[i] for i in range(len(rows))],d)]+=1
        out=Counter()
        for i,a in support.items():
            for j,b in freq.items():out[i+j]+=a*b
        support=out
    return sum(a for i,a in support.items() if i>=current)/sum(support.values())
def main():
    rng=np.random.default_rng(6823)
    for i in range(120):
        cells=[]
        for j in range(1+i%3):
            n=int(rng.integers(1,6))
            u=rng.dirichlet(np.ones(int(rng.integers(2,6))))
            x,y=rng.multinomial(n,u,size=2)
            cells.append(tuple((int(a+b),int(a),float(c)) for a,b,c in zip(x,y,u) if a+b))
        for d in [True,False]:
            a=brute(cells,d)
            assert abs(a-e.tail(cells,d))<1.e-15
            assert abs(a-e.tail(cells[::-1],d))<1.e-15
    for k in [0,9,24,47,48]:
        r=((48,k,.33),(48,48-k,.67))
        for d in [True,False]:
            value=score(r,[k,48-k],d)
            top=sum(math.comb(48,i)**2 for i in range(49) if score(r,[i,48-i],d)>=value)
            assert float(Fraction(top,math.comb(96,48)))==e.tail([r],d)
    print('240 brute-force tails and 10 48+48 two-cell cases verified')
if __name__=='__main__':main()
