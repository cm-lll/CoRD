"""Post hoc: same reference, CP, RESCAL all given a single common distribution of layer shapes."""
from summary import D,old,pd,save,flat,read,compute,math
import forms
from verify import js,law
def main():
    A=pd.read_csv(old/'contrasts.csv');data=[]
    for row in A[A.unit=='seed'].itertuples():
        b=row.bank;t=row.block;i=int(row.i)
        x=flat(read(old/'hist'/f'{b}-{t}-ref_0.gz'))
        z=[flat(read(old/'hist'/f'{b}-{k}-{t}-{i}.gz')[0]) for k in ('cp','rescal')]
        cp,r=[compute(x,f) for f in z]
        J=cp[0]-r[0];C=cp[2]-r[2]
        assert max(abs(row.J-J),abs(row.truth-C))<1e-10
        cells=list(map(forms.cells,[x]+z))
        masses=[law({k:sum(v.values()) for k,v in s.items()}) for s in cells]
        shared=set.intersection(*[set(f) for f in masses])
        weights={k:min(m[k] for m in masses) for k in sorted(shared)}
        rho=math.fsum(weights.values())
        assert rho>0
        d,e=[math.fsum(w*js(law(cells[0][k]),law(f[k])) for k,w in weights.items())/rho for f in cells[1:]]
        data.append(dict(bank=b,block=t,fit=i,J=J,C=C,matched=cp[3]-r[3],common=d-e,CP=d,R=e,overlap=rho))
    x=pd.DataFrame(data);save('three_networks',x)
    for a in (x,x.groupby(['bank','block']).mean()):
        mask=a.J*a.C<0
        print(len(a),'mean overlap',a.overlap.mean(),'min',a.overlap.min())
        for k in ('C','matched','common'):
            h=a.J*a[k]<0
            print(k,'reversed',sum(h),'same reversals',sum(h&mask),'ties',sum(a[k]==0))
        print('differences J and C both over 0.005, 0.01', [sum(mask & (a.J.abs()>v)&(a.C.abs()>v)) for v in (.005,.01)])
    print(x[(x.bank=='Hetionet')&(x.block==3)].mean(numeric_only=True))
if __name__=='__main__':main()
