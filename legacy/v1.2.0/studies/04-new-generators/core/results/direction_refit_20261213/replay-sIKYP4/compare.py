"""Analyze a real/generated graph pair with a common schema, from plain text files."""
import json,subprocess,sys
from pathlib import Path
if __package__:
    from . import generate as g,forms,infer,scoring,mixed
else:import generate as g,forms,infer,scoring,mixed

def law(path,binary):
    # Simple typed undirected graphs only; labels for edges start at 1.
    fields=[list(map(int,r.split())) for r in Path(path).read_text().splitlines() if r.strip()]
    (n,m),t,*edges=fields
    if len(t)!=n or not (0<n<=192 and m==len(edges) and all(0<=i<16 for i in t)):
        raise ValueError('Invalid header, number of vertices or number of edges')
    seen=set();signature={}
    for u,v,label in edges:
        if not 0<=u<n or not 0<=v<n or u==v or not 1<=label<=30 or tuple(sorted((u,v))) in seen:
            raise ValueError('Only simple undirected edges numbered from 1')
        seen.add(tuple(sorted((u,v))))
        ends=tuple(sorted((t[u],t[v])))
        if signature.setdefault(label,ends)!=ends:raise ValueError('A relation has incompatible type pairs')
    raw=subprocess.run([str(binary)],input=Path(path).read_bytes(),capture_output=True,check=True)
    out={k:{} for k in range(3,7)}
    for line in raw.stdout.decode().splitlines():
        k,word,num=line.split()
        out[int(k)][tuple(map(int,word.split(',')))]=int(num)
    return out,signature

def compare(left,right,seed=0):
    """Each arm, including the pooled arm, uses at most 48 draws per side."""
    binary=g.D/'census'
    a,u=law(left,binary);b,v=law(right,binary)
    if any(u[k]!=v[k] for k in u.keys()&v.keys()):raise ValueError('Incompatible type schemas')
    infer.setup();records={};mix=[];Cmix=Bmix=0.
    def run(k,obs,B,C):
        frame=g.p.Allocation([r[:3] for r in obs])
        rec=dict(layer_tuple_js=B,alignment_js=C,total_js=B+C,groups=len(obs),H=frame.H)
        if not obs:
            assert C<1e-10
            rec.update(estimate=0.,status='no_alternative',draws_per_source=0)
        elif max(len(forms.u_law(row[0])) for row in obs)>20:
            rec.update(status='exact_only_outside_validated_support')
        else:
            pair,fr=g.cases.draw('example-'+str(k),(frame,obs),seed)
            y=mixed.single(pair,fr)
            rec.update(status='sampled',draws_per_source=48,estimate=y['new'],previous=y['previous'],half=y['half'],
                       direct=y['direct'],selected_slots=[y['n4'],y['n5'],y['n6']])
        records[k]=rec
    for k in range(3,7):
        if not a[k] or not b[k]:
            records[k]={'status':'no_multirelation_subgraphs'}
            continue
        A,B=[{x:n/denom for x,n in z.items()} for z in (a[k],b[k]) for denom in [sum(z.values())]]
        obs,C,M=g.p.rows(A,B,'graph')
        run(k,obs,M,C)
        if k>=4:
            mix.extend((key,r/3,s/3,*rest) for key,r,s,*rest in obs)
            Cmix+=C/3;Bmix+=M/3
    if all(x[k] for x in (a,b) for k in range(4,7)):
        run(456,mix,Bmix,Cmix)
    else:records[456]={'status':'missing_scale'}
    return records

if __name__=='__main__':
    if len(sys.argv) not in (3,4):
        raise SystemExit('python compare.py real.txt generated.txt [seed]')
    print(json.dumps(compare(*sys.argv[1:3],seed=int(sys.argv[3]) if len(sys.argv)==4 else 0),indent=2))
