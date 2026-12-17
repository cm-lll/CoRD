"""Build the numeric columns for the eight main tables and check printed precision."""
from pathlib import Path
import csv
import pandas as pd
import numpy as np


def read(path):
    return pd.read_csv(path, float_precision='round_trip', keep_default_na=False)


def row(frame, **filters):
    for col, val in filters.items():
        frame = frame[frame[col] == val]
    if len(frame) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(frame)}")
    return frame.iloc[0]


def tables(base, total, out):
    two = base/'02-seven-datasets'
    three = base/'03-counts-and-HGEN'/'results'/'review_checks_20261213'
    four = base/'04-new-generators'
    five = base/'05-scale-robustness'
    banks = ['ACM','DBLP','Hetionet','IMDB','LastFM','MovieLens','PubMed']
    def export(n, columns, records):
        df = pd.DataFrame(records, columns=columns.split())
        df.to_csv(out/f'table_{n}.csv', index=False, float_format='%.15g')
        return df

    result = {}
    sizes = read(two/'reference_sizes.csv')
    targets = pd.concat([read(p) for p in sorted((two/'results').glob('smoothing_*/targets.csv'))])
    t = targets[targets.arm == 'cp']
    assert len(t) == 167
    fields = ['rho','B','C']
    means = t.groupby(['bank','block'])[fields].mean().groupby('bank').mean()
    def span(a):
        return str(a.min()) if a.min() == a.max() else f'{a.min()}--{a.max()}'
    rows = []
    for bank in banks:
        s = sizes[sizes.bank == bank]
        assert len(s) == 6 and (s.nodes == 192).all()
        rows.append([bank, span(s.types), span(s.layers), span(s.edges),
                     int((t.bank == bank).sum()), *means.loc[bank]])
    rows.append(['Overall','','','',len(t),*means.mean()])
    result[1] = export(1, 'bank types layers edges pairs overlap B C', rows)
    pool = two/'results'/'pooled_comparators_20261213'
    d = read(pool/'contrasts.csv')
    reports = read(pool/'paired.csv.gz')
    reports = reports[(reports.kind == 'current') & (reports.k == 3)]
    methods = ['pgd','aug','wl','fd','poolhalf','combined']
    columns = {}
    # For nonzero targets, average outputs within reference graph before datasets.
    # Controls summarize all reports, separately for each source of variation.
    for arm, field in [('cp','observed'),('equal','matched'),('self','same'),('shapes','group_only')]:
        g = reports[reports.arm == arm].copy()
        assert len(g) == (504 if arm == 'self' else 501)
        assert len(g.groupby(['bank','block']))==42
        if arm in ('cp','equal'):
            assert g.key.nunique() == 167 and g.groupby('key').size().eq(3).all()
            assert g.groupby('key').C.nunique().eq(1).all()
            v = g.groupby(['bank','block'])[['C'] + methods].mean().groupby('bank').mean().loc[banks]
            assert (v[['pgd','aug','wl']].lt(v.C,axis=0)).all().all()
            assert (v.fd > v.C).all()
            column = v.mean().values
            published = read(pool/'main.csv')
            for i,method in enumerate(methods):
                rec = row(published,kind='current',arm=arm,bank='ALL',method=method,k=3)
                assert np.allclose([column[0],column[i+1]], [rec.truth,rec.estimate],atol=1e-12,rtol=0)
        else:
            assert np.allclose(g.C.astype(float),0,atol=1e-12,rtol=0)
            column = np.r_[0.0,g[methods].mean().values]
            published = read(pool/'main_zeros.csv')
            for i,method in enumerate(methods):
                rec = row(published,kind='current',arm=arm,bank='ALL',method=method,k=3)
                assert abs(column[i+1] - rec['mean'])<1e-12
        columns[field]=column
    rows=zip(['exact','pgd','pgd_tensor','wl','direct','half','model'],*columns.values())
    result[2] = export(2, 'method observed matched same group_only', rows)

    keep = d[(d.kind == 'current') & (d.k == 3) & (d.subset == 'both')]
    rows = []
    for arm in ('cp','equal'):
        for bank in banks + ['ALL']:
            g = keep[(keep.arm == arm) & (keep.bank == bank)]
            m = row(g, method='combined')
            rows.append([arm,bank,m.truth,m.estimate]+[row(g,method=k).mae for k in
                        ('pgd','aug','wl','fd','poolhalf','combined')])
    result[3] = export(3, 'arm bank exact model_mean pgd pgd_tensor wl direct half model', rows)

    summary = read((four/'recomputed' if (four/'recomputed').exists() else four)/'summary.csv')
    combined = read(total/'joint-by-family.csv')
    rows = []
    for target in ('obs','matched','total'):
        for family in ('cp','rescal','vae','bcm','gae'):
            if target == 'total':
                m = row(combined, family=family)
                truth, prefix = m.J, 'err_'
            else:
                m = row(summary, target=target, family=family)
                truth, prefix = m.truth, 'mae_'
            rows.append([target,family,truth]+[m[prefix+k] for k in
                        ('pgd','direct','half','combined','unregularized','reuse')])
    result[4] = export(4, 'target family exact pgd direct half model retained_direct retained_half', rows)

    hgen = read(three/'hgen'/'summary.csv')
    rows = []
    for arm in ('cp','equal'):
        for bank in ('IMDB','PubMed'):
            v = row(hgen,bank=bank,arm=arm,part='all')
            rows.append([arm,bank,v.truth,v.pgd,v.direct,v.poolhalf,v.combined,v.frame_half])
    result[5] = export(5, 'arm bank exact pgd direct half model retained_half', rows)

    robust = read(five/'robust.csv')
    rows = []
    for target in ('obs','matched'):
        for method in ('pgd','direct','half'):
            v = row(robust,target=target,vs=method)
            rows.append([target,method,v.gain,v.lo,v.hi,v.min_bank,v.min_family])
    result[6] = export(6, 'target baseline gain lower upper omit_dataset omit_setting', rows)

    summary = read(three/'budget_summary.csv')
    trials = read(three/'frame_pairs.csv')
    rows = {p: [p] for p in ['model','retained_direct','retained_half','grid_direct','grid_half','census']}
    for arm in ('cp','equal'):
        v = row(summary,arm=arm,metric='cpu',bank='ALL')
        x = trials[(trials.kind == 'cp') & (trials.arm == arm)].copy()
        assert len(x) == 167*3
        ms = pd.to_numeric(x.cpu).groupby(x.tag).median().median()*1000
        rows['model'] += [v.combined, 1000*v.rel_med]
        for k in ('direct','half'):
            errors = (x[k]-x.truth).abs()
            mae = errors.groupby([x.bank,x.block]).mean().groupby('bank').mean().mean()
            rows['retained_'+k] += [mae,ms]
            rows['grid_'+k] += [v.grid if k == 'direct' else v.grid_half, 1000*v.grid_med]
        rows['census'] += [0, 1000*v.exact_med]
    result[7] = export(7, 'procedure obs_mae obs_ms matched_mae matched_ms', rows.values())

    scale, timing = read(five/'scale.csv'), read(five/'conditional_stats.csv')
    rows = []
    for bank in banks:
        v = row(scale,bank=bank,arm='bcm')
        rows.append([bank,int(v.n),int(v.m),v.attempts,v.medCPU]+
                    [row(timing,bank=bank,matched=m).medCPU for m in (0,1)])
    result[8] = export(8, 'bank nodes edges tries retained_s obs_s matched_s', rows)
    return result


def check(tables):
    # The transcription is only read after the computations finish.
    golden = Path(__file__).with_name("paper_values.csv")
    count = 0
    with golden.open() as f:
        for item in csv.DictReader(f):
            i, k, expected = int(item['row']), item['field'], item['printed']
            n = int(item['table'])
            val = tables[n].iloc[i][k]
            if '--' in expected or isinstance(val, str):
                ok = str(val) == expected
            else:
                decimals = len(expected.split('.')[1]) if '.' in expected else 0
                tol = .5 * 10**(-decimals) if decimals else .5
                ok = np.isfinite(val) and abs(val-float(expected)) <= tol + 1e-12
            if not ok:
                raise ValueError(f'Table {n}, row {i}, {k}: computed {val}, printed {expected}')
            count += 1
    if count != 434:
        raise ValueError(f'Expected 434 checked cells, got {count}')
    print(f'PASS: {count} cells across Tables 1–8 at the precision shown in the paper.')

