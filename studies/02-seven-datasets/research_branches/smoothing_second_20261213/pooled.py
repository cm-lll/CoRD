"""Pooled conditional counts. Identity across draws uses canonical group keys, never local slot numbers."""
import itertools
from scipy.special import gammaincc, rel_entr, entr
from confirm import *
import pilot
from collections import defaultdict

def summarize(rows):
    pool={}
    o=[]
    for _,_,_,_,pair,frame,m in rows:
        for _,it in itertools.groupby(pilot.cells(pair,frame),lambda v:v[0]):
            g=list(it)
            key=tuple(z[1] for z in g)
            n,pi=g[0][2:4]
            u,x,y=np.asarray([a[4:] for a in g]).T
            if key not in pool:pool[key]=[0,u,0.,0.]
            v=pool[key]; v[0]+=n; v[2]+=x; v[3]+=y
            o.append((key,pi,frame['H']*n/(48*len(rows))))
    assert sum(m[0] for m in pool.values())==48*len(rows)
    return pool,o

def pooled(rows):
    pool,o=summarize(rows)
    x,y,u,N,t,pi=map(np.concatenate,zip(*[(pool[g][2]/pool[g][0],pool[g][3]/pool[g][0],pool[g][1],
                                  np.full(len(g),pool[g][0]),np.full(len(g),m),np.full(len(g),p)) for g,p,m in o]))
    wt=t/sum(m for g,p,m in o)
    def D(px,q):
        m=pi*px+(1-pi)*q
        return float(t@((pi*rel_entr(px,m)+(1-pi)*rel_entr(q,m))/(entr(pi)+entr(1-pi))))
    k=np.concatenate([np.full(len(g),len(g)) for g,p,m in o])
    fx=(x*N+.5)/(N+k*.5)
    fy=(y*N+.5)/(N+k*.5)
    F=D(fx,fy)
    dx,dy=x-u,y-u
    vx,vy=[max(1.e-12,wt@(a*(1-a)/(N-1))) for a in (x,y)]
    bx,by=[wt@(a*a) for a in (dx,dy)]
    a=bx/(bx+vx)
    b=by/(by+4*vy)
    px=u+a*dx
    q=u+b*dy
    U=D(px,q)
    v=wt@(dx*dy)
    # When Q departs substantially from the placement law, trust direct smoothing.
    z=by/(by+2*vy)
    # For sparse counts the pooled gap may have a considerable positive bias.
    e=wt@((x-y)**2)
    w=e/(e+vx+vy)
    h=wt@((fx-fy)**2)
    return dict(poolhalf=F,U=U,z=z,w=w,vx=vx,vy=vy,bx=bx,by=by,core=F*z+(1-z)*U,common=v,
                fshrink=F*w,fd=D(x,y),prior=D(fx,u),hp=h)

def runmany(p):
    init()
    d=defaultdict(list)
    for r in inputs():
        d[r[:3]].append(r)
    scored=pd.read_csv(W/'paired.csv',float_precision='round_trip').set_index(['access','tag','arm','trial'])
    out=[]
    for key,rr in d.items():
        rr.sort(key=lambda a:a[3])
        assert len(rr)==9 and [r[3] for r in rr]==list(range(9))
        for k in (1,3,9):
            for j in range(0,9,k):
                rows=rr[j:j+k]
                a=scored.loc[[key+(i,) for i in range(j,j+k)]]
                b=pooled(rows)
                if k==1:assert abs(a.half.iloc[0]-b['poolhalf'])<2e-13
                st=-np.log(a.pstar.clip(1e-200,1.)).sum()
                pval=gammaincc(k,st)
                out.append(dict(access=key[0],tag=key[1],arm=key[2],trial=j,k=k,
                     pval=pval,passed=pval<=.05/exact.FAMILY,**b,**a[['bank','block','i','C']].iloc[0].to_dict(),
                     **a[['half','old','improved','old_raw','raw','no_common','H']].mean().to_dict()))
    t=pd.DataFrame(out)
    t.to_csv(W/p,index=False)
    return t

