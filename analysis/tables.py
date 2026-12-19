"""Rebuild the 19 manuscript tables from derived records, in publication units."""
import re
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['ACM','DBLP','Hetionet','IMDB','LastFM','MovieLens','PubMed']
FAMILIES = {'bcm':'BCM','cp':'TenGAN-CP','rescal':'TenGAN-R','vae':'VGAE'}
METHODS = {'direct':'Direct','half':'Half','adaptive':'Adaptive','flat':'Joint','new':'CoRD'}
KEY = ['series','tag','trial','control']


def read(p):
    return pd.read_csv(p, float_precision='round_trip')


def name(x):
    return x.replace('LastFM','Last.fm')


def fmt(xs, digits=2):
    return [f'{x:.{digits}f}' for x in xs]


def best(xs):
    return [r'\textbf{' + s + '}' if x == min(xs) else s
            for x, s in zip(xs, fmt(xs, 1))]


def reduce_mae(data, errors):
    # Each reference (or HGEN fit) gets the same weight within its dataset.
    return errors.groupby([data.bank,data.unit]).mean().groupby(level=0).mean()


def by_method(d, target):
    cols = ['pgd'+target] + [target+'_'+m for m in METHODS]
    e = d[cols].sub(d[target],axis=0).abs()*1e6
    assert not e.isna().any().any()
    return reduce_mae(d,e)


def make(work, appendix):
    app = appendix/'expected'
    freq = work/'CoRD-frequency-replay/expected'
    raw = read(freq/'reports.csv.gz')
    flat = read(freq/'flat_rows.csv.gz')
    pgd = read(work/'CoRD-typedPGD/expected/reports.csv.gz')
    d = raw[raw.n==24576].merge(flat,on=KEY,validate='1:1')
    d['unit'] = np.where(d.family=='hgen',d.fit.astype(str),d.block.astype(str))
    d['J_new'] = d.B_new + d.C_new
    for m in ('direct','half','adaptive'):
        d['J_'+m] = d.B_raw + d['C_'+m]
    z = d.merge(pgd[KEY+['pgdC','pgdJ','cordC','cordJ']],on=KEY,validate='1:1')
    assert len(z)==4158
    for t in 'CJ':
        np.testing.assert_allclose(z[t+'_new'],z['cord'+t],rtol=0,atol=1e-12)
    main = z[z.control=='real']
    assert main.tag.nunique()==336 and len(main)==1008
    tables = {}
    def add(table,*values):
        tables.setdefault(table,[]).append([str(s) for s in values])
    for t in 'CJ':
        add('main','Refs. 5--6', *best(by_method(main[main.block>=5],t).mean()))
        errors = by_method(main,t)
        for b in NAMES:
            add('main',name(b),*best(errors.loc[b]))
        add('main','All refs.',*best(errors.mean()))
    for key,title in [('same','Same graph'),('groups','Groups only'),('align','Alignment'),('weak','Weak')]:
        for t in ('C' if key=='groups' else 'CJ'):
            add('controls',title+' $'+t+'$',*best(by_method(z[z.control==key],t).mean()))

    observed = d[(d.control=='real') & d.family.isin(FAMILIES)]
    for base,correction in [('Empirical','B_raw'),('Corrected','B_new')]:
        for label,component in [('Adaptive','C_adaptive'),('CoRD','C_new')]:
            vals=[]
            for series in ('archive','fresh'):
                h = observed[observed.series==series]
                assert len(h)==1008
                vals += [(h[component]-h.C).abs().mean()*1e6,
                         (h[correction]+h[component]-h.J).abs().mean()*1e6]
            add('ablation',base,label,*fmt(vals))

    stats = read(ROOT/'reference_stats.csv')
    graph = read(ROOT/'analysis/graph_aggregates.csv').set_index('bank')
    assert graph.pairs_testing_overlap.sum()==63 and graph.max_edge_overlap.max()==0
    for b in NAMES:
        sub = stats[stats.bank==b]
        def limits(k):
            a,h = sub[k].min(),sub[k].max()
            return str(a) if a==h else f'{a}--{h}'
        add('dataset',name(b),*[limits(k) for k in ['types','relations','edges']],
            graph.loc[b,'max_vertex_overlap'])

    def profile(label,key,v):
        for suffix in ('','_new'):
            add(label,key if not suffix else '', 'CoRD' if suffix else 'Exact',
                *fmt([v[t+suffix] for t in 'BCMJ'],5),f'{v.rho:.3f}' if suffix else '---')

    for b in NAMES:
        for fam,model in FAMILIES.items():
            v = main[(main.bank==b)&(main.family==fam)].mean(numeric_only=True)
            add('fullprofiles',name(b) if fam=='bcm' else '',model.replace('TenGAN-',''),
                *fmt([v[t+s] for t in 'BCMJ' for s in ('','_new')],4))
    extra = d[(d.control=='real') & (d.series=='archive')]
    for b,count in [('IMDB',9),('PubMed',16)]:
        h = extra[(extra.family=='hgen') & (extra.bank==b)]
        assert h.fit.nunique()==count and len(h)==6*count
        profile('hgen',b,h.groupby('fit').mean(numeric_only=True).mean())

    for lo,hi in [(1,6),(1,3),(4,6),(5,6)]:
        h = main[main.block.between(lo,hi)]
        ys=[]
        for t in 'CJ':
            avg = by_method(h,t).mean().to_numpy()
            ys.append(100*(1-avg[-1]/avg[[0,1,2,4]]))
        add('refs',f'{lo}--{hi}',*fmt(np.array(ys).T.ravel()))
    paired = read(app/'paired_diagnostics.csv')
    for t in 'CJ':
        for b in NAMES:
            q = paired[(paired.ref==1)&(paired.target==t)&(paired.bank==b)]
            assert list(q.baseline)==['pgd'+t,t+'_direct',t+'_half',t+'_flat']
            add('paired',name(b),*[f'$[{u*1e6:.1f},{v*1e6:.1f}]$' for u,v in q[['q025','q975']].values])
    for row in read(work/'matches.csv').itertuples(index=False,name=None):
        add('common',row[0],f'{row[1]*100:.1f}',*fmt(row[2:],5))
    for fam,model in FAMILIES.items():
        profile('profiles',model,main[main.family==fam].mean(numeric_only=True))
    for method,title in METHODS.items():
        v=[]
        for family,size in [('gae',84),('threshold_cp',167),('hgen',50)]:
            x=extra[extra.family==family]
            assert len(x)==size*3
            for t in 'CJ':
                v.append(reduce_mae(x,(x[t+'_'+method]-x[t]).abs()).mean()*1e6)
        add('extra',title,*fmt(v))

    budgets = read(app/'budgets.csv')
    for n,h in budgets.groupby('n'):
        fields=[]
        for t in 'BCJ':
            a=h.set_index('target').loc[t]
            fields += [f'${a.mean_signed*1e6:+.1f}$',f'{a.mean_within_pair_sd*1e6:.1f}']
        add('budgets',f'{n:,}',*fields)
    experiments=read(work/'sensitivity_records.csv')
    additional=read(work/'extra.csv')
    groups=[('real','Main'),('same','Same graph'),('groups','Groups only'),
            ('align','Alignment'),('weak','Weak'),('gae','GAE'),
            ('threshold_cp','Thresholded CP'),('hgen','HGEN')]
    for key,title in groups:
        if key in ('gae','threshold_cp','hgen'):
            h=additional[additional.family==key]
        else:
            h=experiments[experiments.control==key].copy()
            h['unit']=h.block
        cols=['defaultC','groupC','defaultJ','groupJ','halfJ','oneJ']
        err=pd.DataFrame({k:(h[k]-h[k[-1]]).abs()*1e6 for k in cols})
        add('sensitivity',title,*fmt(reduce_mae(h,err).mean()))
    mixed=read(work/'mixture_summary.csv').query("target=='C' and dataset=='Mean'")
    for alpha,h in mixed.groupby('alpha'):
        cols=['directC','halfC','jointC','null_only_C','cordC']
        add('mixed',f'{alpha:.2f}',f'{h.truth.iloc[0]:.6f}',*fmt(h.set_index('method').mae.loc[cols]*1e6))
    for row in read(work/'ablation.csv').itertuples(index=False,name=None):
        add('conditional',row[0],*fmt(row[2:]))
    nested = read(work/'joint_budgets.csv')
    expected = read(ROOT/'tables/joint_budgets.csv')
    pd.testing.assert_frame_equal(nested, expected, check_exact=False, rtol=0, atol=1e-6)
    for row in nested.itertuples(index=False, name=None):
        add('jointbudgets', f'{row[1]:,}', *fmt(row[2:]))
    for a in read(app/'medium_sizes.csv').itertuples():
        add('med', 'All' if a.k=='all' else f'{int(a.k):,}',f'{int(a.wins)}/{int(a.count)}',
            f'{100*a.accept:.1f}'+r'\%', *fmt([a.exact,a.sample],3),*fmt([a.MAE_C,a.MAE_J],6))
    for a in read(app/'score_timings.csv').itertuples():
        add('time','All' if a.bank=='all' else name(a.bank),
            *fmt([1000*a.direct,1000*a.half,1000*a.joint,1000*a.cord,a.PGD]))
    err=read(work/'medium.csv').groupby(['bank','k','method'])[['errC','errJ']].mean()
    ours=err.xs('cord',level='method')
    for method,title in METHODS.items():
        m={'new':'cord','flat':'joint'}.get(method,method)
        h=err.xs(m,level='method')
        assert len(h)==20
        wins=['---','---'] if m=='cord' else [str(w)+'/20' for w in (h>ours+1e-13).sum()]
        add('medium',title,*fmt(h.mean()*1e6),*wins)
    return tables


def from_tex(path):
    s = path.read_text(encoding='utf-8')
    main, appendix = s.split(r'\begin{appendices}',1)
    result={}
    for part, size in ((main,3),(appendix,16)):
        blocks = re.findall(r'\\begin\{table\}(.*?)\\end\{table\}',part,re.S)
        if len(blocks)!=size:
            raise ValueError(f'Expected {size} tables in this section, found {len(blocks)}')
        for block in blocks:
            label=re.search(r'\\label\{tab:([^}]+)\}',block)[1]
            body=block.split(r'\midrule',1)[1].split(r'\bottomrule')[0]
            result[label]=[[s.strip() for s in line.strip()[:-2].split('&')]
                for line in body.splitlines() if '&' in line and line.strip().endswith(r'\\')]
    return result


def compare(rows,expected):
    if list(rows)!=list(expected):
        raise ValueError(f'Table labels or order differ: {list(rows)} vs {list(expected)}')
    for label,values in rows.items():
        want=expected[label]
        if len(want)!=len(values):
            raise ValueError(f'{label}: expected {len(want)} rows, got {len(values)}')
        for i,(a,b) in enumerate(zip(values,want),1):
            if a!=b:
                raise ValueError(f'{label} row {i} differs: {a} vs {b}')


def verify(work,appendix,tex):
    result=make(work,appendix)
    assert len(result)==19
    expected=json.loads((ROOT/'tables/current.json').read_text(encoding='utf-8'))
    compare(result,expected)
    if tex:
        compare(from_tex(tex),result)
    print('Verified 19 tables:',sum(map(len,result.values())),
          'data rows, including row order, rounding and bold minima.')
