"""Recompute Tables 1–3 and A1–A2 from archived trials and nested samples."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .check_sensitivity import ablations

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['ACM', 'DBLP', 'Hetionet', 'IMDB', 'LastFM', 'MovieLens', 'PubMed']
FAMILIES = {'bcm': 'BCM', 'cp': 'TenGAN-CP', 'rescal': 'TenGAN-R', 'vae': 'VGAE'}
METHODS = ('direct', 'half', 'adaptive', 'flat', 'new')
KEY = ['series', 'tag', 'trial', 'control']
LAYOUT = {'main': 18, 'controls': 7, 'ablation': 11, 'extra': 14, 'jointbudgets': 8}
SIZES = (144, 1536, 6144, 24576)


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def fmt(values, digits=2, minima=None):
    labels = [f'{x:.{digits}f}' for x in values]
    if minima is None:
        return labels
    return [r'\textbf{' + text + '}' if x == low else text
            for x, low, text in zip(values, minima, labels)]


def best(values, digits=2):
    return fmt(values, digits, [min(values)] * len(values))


def by_method(frame, target, pgd=True):
    cols = (['pgd' + target] if pgd else []) + [target + '_' + m for m in METHODS]
    errors = frame[cols].sub(frame[target], axis=0).abs() * 1e6
    assert np.isfinite(errors.to_numpy()).all()
    # Give references (for HGEN, training runs) equal weight within each dataset.
    return errors.groupby([frame.bank, frame.unit]).mean().groupby(level=0).mean()


def check_curve(raw):
    """Figure A1 reports MAEs in bits. The same original draws feed Table A2."""
    curve = read(ROOT / 'tables/budget.csv').set_index(['n', 'target'])
    original = raw[(raw.series == 'archive') & (raw.control == 'real') &
                   raw.family.isin(FAMILIES)]
    assert set(original.n) == set(SIZES) and len(curve) == 2 * len(SIZES)
    for n, h in original.groupby('n'):
        assert h.tag.nunique() == 336 and len(h) == 1008
        for t in 'CJ':
            values = [h[t].mean()]
            for method in ('direct', 'half', 'adaptive', 'new'):
                pred = h['C_' + method]
                if t == 'J':
                    pred = pred + (h.B_new if method == 'new' else h.B_raw)
                values.append((pred - h[t]).abs().mean())
            np.testing.assert_allclose(values, curve.loc[(n, t)].values, rtol=0, atol=1e-12)


def check_timings(work, appendix):
    """Check elapsed times in Section 4.5 independently of the older CPU-time summary."""
    archive = work.parent / 'timing'
    runs = read(archive / 'panel_runs.csv')
    census = read(archive / 'panel_exact.csv').set_index('pair')
    assert len(census) == census.index.nunique() == 336
    assert len(runs) == 1008 and (runs.groupby('pair').size() == 3).all()
    medians = runs.groupby('pair').total_wall_s.median().reindex(census.index)
    assert medians.notna().all() and (census.total_wall_s < medians).sum() == 300
    pairs = read(appendix / 'expected/medium_pairs.csv')
    assert len(pairs) == 20 and (pairs['sample'] < pairs.exact).sum() == 17
    np.testing.assert_allclose(pairs[['sample', 'exact']].median(), [0.315, 9.008],
                               rtol=0, atol=0.0005)
    print("Elapsed times verified: enumeration faster on 300/336 small pairs, "
          "sampling faster on 17/20 medium pairs.")


def make(work):
    freq = work / 'CoRD-frequency-replay/expected'
    raw = read(freq / 'reports.csv.gz')
    check_curve(raw)
    flat = read(freq / 'flat_rows.csv.gz')
    d = raw[raw.n == 24576].merge(flat, on=KEY, validate='1:1')
    assert len(d) == len(flat) == (raw.n == 24576).sum()
    d['unit'] = np.where(d.family == 'hgen', d.fit.astype(str), d.block.astype(str))
    d['J_new'] = d.B_new + d.C_new
    for method in ('direct', 'half', 'adaptive'):
        d['J_' + method] = d.B_raw + d['C_' + method]
    pgd = read(work / 'CoRD-typedPGD/expected/reports.csv.gz')
    z = d.merge(pgd[KEY + ['pgdC','pgdJ','cordC','cordJ']], on=KEY, validate='1:1')
    assert len(z) == len(pgd) == 4158
    for t in 'CJ':
        np.testing.assert_allclose(z[t + '_new'], z['cord' + t], rtol=0, atol=1e-12)

    # Tables 1 and 2. Only the first row of each panel in Table 1 is a subset.
    tables = {label: [] for label in LAYOUT}
    main = z[z.control == 'real']
    subset = main[main.block >= 5]
    assert main.tag.nunique() == 336 and len(main) == 1008
    assert subset.tag.nunique() == 112 and len(subset) == 336
    for t in 'CJ':
        rows = tables['main']
        rows.append(['Refs. 5--6', *best(by_method(subset, t).mean(), 1)])
        errors = by_method(main, t)
        for bank in NAMES:
            rows.append([bank.replace('LastFM', 'Last.fm'), *best(errors.loc[bank], 1)])
        rows.append(['All refs.', *best(errors.mean(), 1)])
    for key, title in [('same', 'Same graph'), ('groups', 'Groups only'),
                       ('align', 'Alignments only'), ('weak', 'Weak alignment changes')]:
        h = z[z.control == key]
        assert len(h) == (126 if key == 'same' else 1008)
        for t in ('C' if key == 'groups' else 'CJ'):
            tables['controls'].append([title + ' $' + t + '$', *best(by_method(h, t).mean(), 1)])

    # Table 3(a). Cross raw and corrected B with raw and corrected C.
    # The complete 336-pair design has equal numbers of trials in each cell.
    observed = d[(d.control == 'real') & d.family.isin(FAMILIES)]
    labels, matrix = [], []
    for b, bcol in [('No','B_raw'), ('Yes','B_new')]:
        for c, ccol in [('No','C_direct'), ('Yes','C_new')]:
            vals = []
            for series in ('archive','fresh'):
                h = observed[observed.series == series]
                assert h.tag.nunique() == 336 and len(h) == 1008
                vals.extend([(h[ccol] - h.C).abs().mean() * 1e6,
                             (h[bcol] + h[ccol] - h.J).abs().mean() * 1e6])
            labels.append([b,c])
            matrix.append(vals)
    minima = np.min(matrix, axis=0)
    for label, row in zip(labels, matrix):
        tables['ablation'].append(label + fmt(row, minima=minima))

    # Table 3(b). Fixed B and the same cap for all three alignment estimates.
    variants = ablations(d)
    for title, setting in [('Generated graphs','Generated'), ('References 5--6','References 5--6'),
                           ('Fresh samples','Fresh samples'), ('Same graph','Same graph'),
                           ('Groups only','Groups only'), ('Alignments only','Alignment'),
                           ('Weak alignment changes','Weak alignment')]:
        values = variants.loc[setting, ['C_pooled', 'C_unpooled', 'C_new']]
        tables['ablation'].append([title, *best(values)])

    # A1. The extra settings have no typed-PGD predictions.
    settings = [(key, name, 84) for key, name in FAMILIES.items()]
    settings.extend([('gae', 'GAE', 84), ('threshold_cp', 'Thresholded CP', 167),
                     ('hgen', 'HGEN', 50)])
    original = d[(d.series == 'archive') & (d.control == 'real')]
    for t in 'CJ':
        for family, title, count in settings:
            h = original[original.family == family]
            assert len(h) == count * 3 and h.tag.nunique() == count
            if family == 'hgen':
                assert h.groupby('bank').fit.nunique().to_dict() == {'IMDB': 9, 'PubMed': 16}
            values = by_method(h, t, pgd=False).mean()
            tables['extra'].append([f'{title} ({count})', *best(values)])

    # A2. The comparison is recomputed from nested draws by joint_budgets.py.
    nested = read(work / 'joint_budgets.csv')
    expected = read(ROOT / 'tables/joint_budgets.csv')
    pd.testing.assert_frame_equal(nested, expected, check_exact=False, rtol=0, atol=1e-6)
    assert list(zip(nested.references, nested.draws)) == [
        (refs, n) for refs in ('1-6','5-6') for n in SIZES]
    for row in nested.itertuples(index=False, name=None):
        tables['jointbudgets'].append([f'{row[1]:,}', *fmt(row[2:])])
    assert {k: len(v) for k, v in tables.items()} == LAYOUT
    return tables


def from_tex(path):
    """Read only printed data rows, including both tabular environments of Table 3."""
    main, appendix = path.read_text(encoding='utf-8').split(r'\begin{appendices}', 1)
    result = {}
    for part, size in ((main, 3), (appendix, 2)):
        blocks = re.findall(r'\\begin\{table\}(.*?)\\end\{table\}', part, re.S)
        if len(blocks) != size:
            raise ValueError(f'Expected {size} tables in this section, found {len(blocks)}')
        for block in blocks:
            label = re.search(r'\\label\{tab:([^}]+)\}', block)[1]
            panels = re.findall(r'\\begin\{tabular\*\}(.*?)\\end\{tabular\*\}', block, re.S)
            if label in result or len(panels) != (2 if label == 'ablation' else 1):
                raise ValueError('Duplicate table or unexpected panel layout in ' + label)
            result[label] = []
            for panel in panels:
                body = panel.split(r'\midrule', 1)[1].split(r'\bottomrule')[0]
                for line in body.splitlines():
                    if '&' in line and line.strip().endswith(r'\\'):
                        result[label].append([cell.strip() for cell in line.strip()[:-2].split('&')])
    return result


def compare(rows, expected):
    if list(rows) != list(expected):
        raise ValueError(f'Table labels or order differ: {list(rows)} vs {list(expected)}')
    for label, values in rows.items():
        want = expected[label]
        if len(want) != len(values):
            raise ValueError(f'{label}: expected {len(want)} rows, got {len(values)}')
        for i, (a, b) in enumerate(zip(values, want), 1):
            if a != b:
                raise ValueError(f'{label} row {i} differs: {a} vs {b}')


def verify(work, appendix, tex):
    check_timings(work, appendix)
    result = make(work)
    expected = json.loads((ROOT / 'tables/current.json').read_text(encoding='utf-8'))
    compare(result, expected)
    if tex:
        compare(from_tex(tex), result)
    print('Verified 5 tables (1, 2, 3, A1, A2):', sum(map(len, result.values())),
          'data rows including order, rounding and bold minima. Figure A1 checked at four budgets.')
