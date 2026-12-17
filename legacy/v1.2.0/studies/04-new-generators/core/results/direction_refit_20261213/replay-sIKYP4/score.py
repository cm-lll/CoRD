"""Fixed-reference, independent alignment and directional JS. Standalone from the audit kit."""
from pathlib import Path
import sys, math, itertools, json, hashlib
from functools import lru_cache
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
if __package__:
    from research_branches.shared_risk_20261212.alignment import shape,js,fixed_order,EDGES
else:from alignment import shape,js,fixed_order,EDGES
ROOT=Path(__file__).resolve().parent
D=ROOT if (ROOT/'sources.json').exists() else ROOT.parents[1]/'results'/'graph_holdout_20261213'
OLD=D/'old' if (D/'old').exists() else D.parent/'shared_risk_20261212'
BANKS=['IMDB','PubMed','ACM','DBLP','MovieLens','LastFM','Hetionet']
def load(f):return json.loads(f.read_text())
def hist(f):
    x=load(f)['counts']
    if not x:return {}
    n=sum(x.values())
    return {tuple(map(int,k.split(','))):v/n for k,v in x.items() if v}
def pool(laws):
    valid=[q for q in laws if q]
    s=defaultdict(float)
    for q in valid:
        for k,v in q.items():s[k]+=v/len(valid)
    return dict(s)
def cells(p):
    h=defaultdict(dict)
    for k,v in p.items():h[form(k)][k]=v
    return dict(h)
def marg(x):return {a:math.fsum(row.values()) for a,row in x.items()}
form=lru_cache(maxsize=200000)(shape)
def mass(x,ev):return math.fsum(v for k,v in x.items() if k in ev)
def chosen(b):
    raw=load(OLD/'replication/selection.json')[b]
    import ast
    return ast.literal_eval(raw['target']),{ast.literal_eval(a):frozenset(tuple(map(int,k.split(','))) for k in v) for a,v in raw['allchoices'].items()}

@lru_cache(maxsize=50000)
def u_law(a):
    """Count all labelled realizations of this tuple, including isolates in each layer."""
    t,layers=a[1]
    orders=fixed_order(t)
    patterns=[(r,sorted(set(sum(((b>>i)&1)<<j for j,i in enumerate(o)) for o in orders))) for r,b in layers]
    freq=Counter()
    for bits in itertools.product(*(c for _,c in patterns)):
        union=0
        for x in bits:union|=x
        if sum(bin(x).count('1') for x in bits)!=bin(union).count('1'):continue
        found={0}
        for _ in range(4):
            for j,(v,w) in enumerate(EDGES):
                if (union>>j)&1 and (v in found or w in found):found.update([v,w])
        if len(found)<5:continue
        colors=[0]*10
        for (r,_),z in zip(patterns,bits):
            for j in range(10):
                if (z>>j)&1:colors[j]=r
        k=t+min(tuple(colors[j] for j in o) for o in orders)
        freq[k]+=1
    total=sum(freq.values())
    assert total>0
    for k,n in freq.items():
        assert form(k)==a and n==len({tuple(k[5+i] for i in o) for o in orders})
    return {k:n/total for k,n in freq.items()}

def event(x,y,a,ev):
    p=x.get(a,{});q=y.get(a,{})
    r=math.fsum(p.values());s=math.fsum(q.values())
    u=mass(p,ev);v=mass(q,ev)
    z=dict(massP=r,massQ=s,rawP=u,rawQ=v,rateP=u/r if r else None,rateQ=v/s if s else None,
           delta=None,bits=0.,aligned=0.,reverse=0.,success=False)
    if not x or not y:return dict(**z,state='undefined')
    if not r or not s:return dict(**z,state='ref_absent' if not r else 'generated_absent')
    gap=u/r-v/s
    bit=max(0.,js(u,v)+js(max(0.,r-u),max(0.,s-v))-js(r,s))
    category='same' if gap>1e-10 else ('opposite' if gap< -1e-10 else 'tie')
    z.update(delta=gap,bits=bit,aligned=bit if category=='same' else 0.,reverse=bit if category=='opposite' else 0.,
            success=category=='same',state=category)
    return z

def contributions(x,y):
    s={a:-js(math.fsum(x.get(a,{}).values()),math.fsum(y.get(a,{}).values())) for a in x.keys()|y.keys()}
    for a in sorted(s):
        p=x.get(a,{});q=y.get(a,{})
        s[a]+=math.fsum(js(p.get(k,0),q.get(k,0)) for k in p.keys()|q.keys())
        assert s[a]>-1e-10
        s[a]=max(s[a],0.)
    return s
def discover(x,y):
    z=contributions(x,y)
    active=sorted(x.keys()&y.keys())
    if not active:return None,frozenset()
    a=max(active,key=lambda i:z[i])
    if z[a]<1e-14:return None,frozenset()
    m,n=math.fsum(x[a].values()),math.fsum(y[a].values())
    return a,frozenset(k for k,v in x[a].items() if v*n>y[a].get(k,0)*m+1e-18)

def score_cell(p,q,r,s,u,model):
    # Only observed k contribute. No prior is needed for K outside the union.
    # A mixture with the structural prediction guarantees positive Q on legal k.
    prior=r/(r+s)
    gain=0.
    mix=math.fsum(model.values())
    for k in p.keys()|q.keys():
        v=p.get(k,0);w=q.get(k,0)
        f=v/r
        g=.5*(u[k]+model.get(k,0)/mix) if mix else u[k]
        norm=prior*f+(1-prior)*g
        gain+=(v*math.log2(f/norm) if v else 0.) + (w*math.log2(g/norm) if w else 0.)
    return gain*.5

def direction(x,y,frozen,oldq,fit,detail=False):
    if not x or not y:return {'defined':False},{}
    cost=contributions(x,y)
    val=Counter({k:0. for k in ['old_pos','old_neg','unseen','compress','anchor_pos','anchor_neg','L','L_old','L_fit','C','unambiguous_mass']})
    val['C']=math.fsum(cost.values())
    rows={}
    for a in sorted(x.keys()&y.keys()):
        p=x[a];q=y[a];u=u_law(a)
        m=math.fsum(p.values());n=math.fsum(q.values())
        assert p.keys()<=u.keys() and q.keys()<=u.keys()
        if len(u)==1:
            val['unambiguous_mass']+=.5*(m+n)
            continue
        w=cost[a]
        if a in frozen:
            e=event(x,y,a,frozen[a])
            val['old_pos']+=e['aligned'];val['old_neg']+=e['reverse']
            val['compress']+=w-e['aligned']-e['reverse']
        else:val['unseen']+=w
        ev=frozenset(k for k,v in p.items() if v/m>u[k]+1.e-12)
        h=event(x,y,a,ev)
        val['anchor_pos']+=h['aligned'];val['anchor_neg']+=h['reverse']
        for name,side in [('L',{}),('L_old',oldq.get(a,{})),('L_fit',fit.get(a,{}))]:
            v=score_cell(p,q,m,n,u,side)
            assert v<=w+1.e-11,(v,w)
            val[name]+=v
        if detail:rows[a]=(h['aligned']-h['reverse'],h['aligned']+h['reverse'])
    assert abs(val['C']-sum(val[v] for v in ['old_pos','old_neg','unseen','compress']))<1e-9
    assert val['anchor_pos']+val['anchor_neg']<=val['C']+1.e-9
    return dict(defined=True,**val),rows

def secondary(b,j,xx,qq):
    # Discovery mixture uses training seeds 0..3 only. Compare every eligible fixed reference
    # versus the remaining four graphs. A missing element in the test set counts as zero wins.
    history=cells(pool(qq[:4]))
    refs=[xx]+[cells(v) for v in qq[4:]]
    rows=[]
    for i,p in enumerate(refs):
        a,ev=discover(p,history)
        for k,v in enumerate(refs):
            if i==k:continue
            h=event(p,v,a,ev)
            rows.append(dict(bank=b,fold=j,ref=i,query=k,reference_ok=bool(p),selected=a is not None,
                       n_fit=sum(bool(q) for q in qq[:4]),**h))
    return rows

def run(job):
    b,j=job
    A,M=chosen(b)
    f=D/f'{b}_{j}'/'laws'
    oldq=cells(pool([hist(OLD/b/'laws'/f'cp_{i}.json') for i in range(14800,14824)]))
    p=hist(f/'ref_0.json');x=cells(p)
    qs=[hist(f/f'cp_{i}.json') for i in range(8)]
    fit=cells(pool(qs[:4]))
    rows=[];placebos=[];sig=[]
    for kind in ('cp','perm','self'):
        flip=Counter()
        for i in range(8):
            src=f/f'{kind}_{i}.json'
            q=hist(src)
            y=cells(q)
            e=event(x,y,A,M[A])
            detail,z=direction(x,y,M,oldq,fit if i>=4 and kind=='cp' else {},True)
            if i<4 or kind!='cp':detail['L_fit']=None
            meta=load(src)
            if q:assert abs(detail['C']-meta['C'])<1e-9
            if kind=='self':assert abs(detail['C'])<1e-9 and detail['L']<1e-10
            rows.append(dict(bank=b,fold=j,kind=kind,i=i,edges=meta['edges'],**e,**detail))
            for a,(v,_) in z.items():flip[a]+=v/8
            if kind=='cp' and q:
                # Preserve the shape margins. Assign both sides the observed mixture within each shape.
                mix={a:{k:(x.get(a,{}).get(k,0.)+y.get(a,{}).get(k,0.)) for k in x.get(a,{}).keys()|y.get(a,{}).keys()}
                     for a in x.keys()|y.keys()}
                def rebased(v):
                    return {a:{k:t*m/math.fsum(mix[a].values()) for k,t in mix[a].items()} for a,m in marg(v).items()}
                left,right=rebased(x),rebased(y)
                null,_=direction(left,right,M,oldq,{})
                assert null['C']<1.e-9 and null['L']<1.e-9
                null['L_fit']=None
                rows.append(dict(bank=b,fold=j,kind='shapes',i=i,edges=None,**event(left,right,A,M[A]),**null))
        if flip:
            rng=np.random.default_rng([1213177,BANKS.index(b),j])
            v=np.array([flip[a] for a in sorted(flip)])
            randomized=rng.choice([-1.,1.],size=(256,len(v)))@v
            sig.append(dict(bank=b,fold=j,kind=kind,net=v.sum(),flips_median=np.median(randomized),
                            flips_95=np.quantile(randomized,.95),rank=np.sum(randomized>=v.sum()-1e-12)))
    for i,k in itertools.combinations(range(8),2):
        a,c=cells(qs[i]),cells(qs[k])
        r=event(a,c,A,M[A])
        z=contributions(a,c) if a and c else {}
        placebos.append(dict(bank=b,fold=j,i=i,k=k,C=sum(z.values()) if z else None,**r))
    return rows,placebos,secondary(b,j,x,qs),sig

def save_outputs(out,blocks):
    out.mkdir(exist_ok=True,parents=True)
    names=['scores','placebos','rediscovery','flips']
    for k,v in zip(names,zip(*blocks)):
        x=pd.DataFrame(itertools.chain.from_iterable(v))
        x.to_csv(out/(k+'.csv'),index=False)
    summarize(out)
def summarize(out):
    x=pd.read_csv(out/'scores.csv')
    assert len(x)==x[['bank','fold','kind','i']].drop_duplicates().shape[0]==672+sum((x.kind=='cp')&x.defined)
    x['changed_sign']=((x.delta>1e-10)&(x.rawP<=x.rawQ+1e-10))
    x['positive']=x.L>1e-10
    for k in ['same','opposite','tie','ref_absent','generated_absent','undefined']:x[k]=x.state==k
    base=['bank','fold','kind']
    raw=['same','opposite','tie','ref_absent','generated_absent','undefined','changed_sign','positive']
    agg=['aligned','reverse','C','old_pos','old_neg','unseen','compress','anchor_pos','anchor_neg','L','L_old','L_fit','rateP','rateQ']
    graph=x.groupby(base)[raw].sum().join(x.groupby(base)[agg].mean())
    graph['major']=graph.same>=5
    graph['rateP']=100*graph.rateP
    graph['rateQ']=100*graph.rateQ
    graph.to_csv(out/'per_graph.csv')
    b=graph.groupby(['bank','kind'])
    tab=b[raw+['major']].sum().join(b[agg].mean())
    tab.to_csv(out/'per_bank.csv')
    y=pd.read_csv(out/'rediscovery.csv')
    y['ref_ok']=y.reference_ok.astype(int)
    stats=[]
    for (b,j),z in y.groupby(['bank','fold']):
        r=z[z.ref_ok==1].groupby('ref').agg(hits=('success','sum'),bits=('aligned','mean'))
        u=x[(x.bank==b)&(x.fold==j)&(x.kind=='cp')&(x.i>=4)]
        stats.append(dict(bank=b,fold=j,fit=z.n_fit.iloc[0],hits=r.loc[0,'hits'],old=u.success.sum(),new_bits=r.loc[0,'bits'],
             old_bits=u.aligned.mean(),n=len(r),rank=int(sum(r.bits>=r.loc[0,'bits']-1e-12)),
             placebo=r.iloc[1:].bits.mean(),placebo_hits=r.iloc[1:].hits.mean()))
    pd.DataFrame(stats).to_csv(out/'recheck.csv',index=False)
    print(tab.xs('cp',level=1).round(6).to_string())
    print(tab.xs('perm',level=1)[['C','anchor_pos','anchor_neg','L','L_old']].round(6).to_string())
    print(pd.DataFrame(stats).groupby('bank').agg({'hits':'sum','old':'sum','new_bits':'mean','old_bits':'mean','rank':'mean'}))
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    target=Path(sys.argv[1]) if len(sys.argv)>1 else D/'analysis'
    with ProcessPoolExecutor(5) as ex:save_outputs(target,list(ex.map(run,itertools.product(BANKS,range(1,5)))))
