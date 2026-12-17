"""Archive the exact denominators, sampler audit and blinded observations."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import gzip, json, time, sys
import pandas as pd
import numpy as np
if __package__:
    from research_branches.preference_validation_20261213 import cases
    from research_branches.scale_transfer_20261213 import forms
    D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
else:
    import cases,forms
    D=Path(__file__).resolve().parent
p=cases.p
def load(name):
    law=json.loads(gzip.decompress((D/'laws'/(name+'.json.gz')).read_bytes()))['laws']
    def norm(z):
        n=sum(z.values())
        if n==0:return {}
        return {tuple(map(int,k.split(','))):v/n for k,v in z.items()}
    return {k:norm(law[str(k)]) for k in range(3,7)}
def pairings(job):
    bank,b,h=job
    pref=bank+'-'+('hgen-ref' if h else str(b)+'-ref_0')
    P=load(pref)
    if h:
        for name in sorted((D/'laws').glob(bank+'-hgen-'+str(b)+'-*.json.gz')):
            tag=name.name[:-8]
            yield tag,'hgen',P,load(tag)
        return
    for i in (0,1):
        q,g=[load(f'{bank}-{b}-{name}_{i}') for name in ['cp','perm']]
        for mode in ['cp','perm','weak','tilt','self','shapes']:
            tag=f'{bank}-{mode}-{b}-{i}'
            if mode in ['cp','shapes'] and not all(q.values()):
                assert not any(q.values())
                print('undefined',tag,flush=True)
                continue
            yield tag,mode,P,{'cp':q,'shapes':q,'perm':g}.get(mode,P)
def build(job):
    bank,b,h=job
    forms.u_law=lru_cache(75000)(forms.u_law.__wrapped__)
    forms.install(p)
    out=[];start=time.time();data=[]
    for tag,m,P,Q in pairings(job):
        obs_mix=[];Bmix=Cmix=0.
        def enter(kk,obs,B,C,cap=None):
            f=p.Allocation([t[:3] for t in obs])
            assert C>=-1.e-12 and C<=f.H+1e-9 and B+C<=1+1e-9
            row=dict(tag=tag,bank=bank,block=b,mode=m,k=kk,C=C,B=B,J=B+C,H=f.H,
                groups=len(obs),maxK=max((len(forms.u_law(t[0])) for t in obs),default=0),
                capacity=cap,reached=bool(cap>=.04-1.e-10) if cap is not None else None)
            out.append(row)
            if not obs:
                assert C<1e-10
                return
            if kk==3:raise AssertionError('unexpected k=3 choice')
            name='guard-12131740-'+('' if kk==5 else f'scale{kk}-')+('' if h else 'fh-')+tag
            for trial in range(9):
                pair,fr=cases.draw(name,(f,obs),trial)
                assert all(len(z)==48 for z in pair)
                data.append((tag,kk,trial,pair,fr))
        for k in range(3,7):
            a,q=P[k],Q[k]
            cap=None
            if m in ('weak','tilt'):
                salt=('' if k==5 else f'scale{k}-')+'guard-12131740-pref-confirm-'+tag
                q,cap=(p.weak if m=='weak' else cases.tilt)(a,salt)
            obs,C,B=p.rows(a,q,m)
            if m in ('weak','tilt'):assert abs(C-min(cap,.04))<1e-9 and B<1e-10
            if m in ('self','shapes'):assert C<1e-10
            if m!='shapes':
                total=sum(p.js(a.get(x,0.),q.get(x,0.)) for x in a.keys()|q.keys())
                assert abs(B+C-total)<1e-9
            enter(k,obs,B,C,cap)
            if k>=4:
                obs_mix.extend((key,r/3,s/3,*rest) for key,r,s,*rest in obs)
                Bmix+=B/3;Cmix+=C/3
        enter(456,obs_mix,Bmix,Cmix)
    dst=D/'draws'/f'{bank}-{b}.json.gz'
    z=gzip.compress(json.dumps(data,separators=(',',':')).encode(),compresslevel=2,mtime=0)
    dst.write_bytes(z)
    (D/'draws'/f'{bank}-{b}.meta').write_text(json.dumps(out))
    print(dst.name,len(out),len(data),max(v['maxK'] for v in out),round(time.time()-start,1),flush=True)
    return out
def main(stage):
    (D/'draws').mkdir(exist_ok=True,parents=True)
    jobs=[]
    if stage in ('base','all'):jobs=[(b,f,False) for f in cases.FOLDS for b in cases.BANKS]
    for phase in (['archive','new'] if stage=='all' else ['archive' if stage=='base' else 'new']):
        jobs+=sorted(set((t['name'].split('-')[0],int(t['name'].split('-')[2]),True)
                      for t in json.loads((D/(phase+'_census.json')).read_text()) if '-hgen-' in t['name'] and not t['name'].endswith('ref')))
    assert len(jobs)=={'base':60,'new':7,'all':67}[stage]
    out=[]
    with ProcessPoolExecutor(14) as pool:
        for f in as_completed(pool.submit(build,x) for x in jobs):out.extend(f.result())
    tab=pd.DataFrame(out).sort_values(['tag','k'])
    assert not tab.duplicated(['tag','k']).any()
    miss=sum(not any(r['counts'].values()) for r in json.loads((D/'cp_census.json').read_text()) if '-cp_' in r['name'])
    assert len(tab)==dict(all=554-2*miss,base=540-2*miss,new=14)[stage]*5
    if stage=='new':tab=pd.concat((pd.read_csv(D/'base.csv',float_precision='round_trip',low_memory=False),tab)).sort_values(['tag','k'])
    tab.to_csv(D/('base.csv' if stage=='base' else 'targets.csv'),index=False)
    print('validated',len(tab),'targets; max support',tab.maxK.max())
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'all')
