"""Table A2. Reuse the original draws for Joint and CoRD at four budgets.

Called by replay.py in its temporary workspace. The input directory contains
the extracted CoRD-frequency-replay archive. No new graphs or fits are used.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import rel_entr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'cord'))
import estimator as est

METHODS = ['joint_C', 'null_C', 'cord_C', 'joint_J', 'cord_J']
KEY = ['tag', 'trial', 'control', 'n']
FAMILIES = ['bcm', 'cp', 'rescal', 'vae']
SIZES = [144, 1536, 6144, 24576]


def joint_total(x, y, n):
    """Apply the group-frequency correction once to all joint types."""
    keys = sorted(x.keys() | y.keys())
    a, b = [np.array([hist.get(i, 0) for i in keys]) for hist in (x, y)]
    assert a.sum() == b.sum() == n
    p, q = a / n, b / n
    mid = (p + q) / 2
    raw = (rel_entr(p, mid) + rel_entr(q, mid)).sum() / (2 * est.LN2)
    size = np.full_like(a, n)
    chance = est.null_cost(a, b, size, size, np.full(len(a), .5), np.ones(len(a))).sum()
    g = est.penalties(2*n)
    base = ((g[a] + g[b] - g[a+b]).sum() - np.sum(p*b/(a+b))) / (2*n*est.LN2)
    return est.combine(raw, chance, base)['new']


def reports(folder):
    # The original routine recreates the same group-only draws and nested
    # hypergeometric subsamples as Figure A1, using the stored seeds.
    sys.path.insert(1, str(folder / 'src'))
    from data import budgets, jobs, multi_data
    for job in jobs():
        if job[0] != 'multi' or '-gae-' in job[1].name:
            continue
        for meta, trial, control, x, y, truth in multi_data(job):
            family, bank, block, tag, _ = meta
            assert family in FAMILIES and control in ('real', 'groups')
            for n, left, right in budgets(x, y, tag, trial, control):
                score = est.estimate(left, right)
                total = joint_total(left, right, n)
                yield dict(bank=bank, block=int(block), tag=tag, trial=trial,
                           control=control, n=n, C=truth['obs'], J=truth['J'],
                           cord_C=score['obs']['new'], null_C=score['obs']['pooled'],
                           cord_J=score['J'], joint_J=total,
                           joint_C=max(0., total - score['B']['new']))


def validate(frame, folder):
    def read(name):
        return pd.read_csv(folder / 'expected' / (name + '.csv.gz'),
                           float_precision='round_trip').query("series == 'archive'")
    legacy = read('reports')
    orig = legacy[legacy.family.isin(FAMILIES) & legacy.control.isin(['real', 'groups'])]
    check = frame.merge(orig, on=KEY+['bank', 'block'], validate='1:1', suffixes=('', '_old'))
    assert len(check) == len(frame) == len(orig) == 8064
    for col, older in [('C','C_old'), ('J','J_old'), ('cord_C','C_new'), ('null_C','C_pooled')]:
        np.testing.assert_allclose(check[col], check[older], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(check.cord_J, check.B_new + check.C_new, atol=1e-12, rtol=0.)
    ref = read('flat_rows')
    ref['n'] = 24576
    check = frame.merge(ref, on=KEY, validate='1:1')
    assert len(check) == 2016
    for target in ('C', 'J'):
        np.testing.assert_allclose(check['joint_'+target], check[target+'_flat'], atol=1e-12, rtol=0.)
    assert (frame[frame.control == 'groups'].C == 0).all()
    assert (frame.null_C <= frame.cord_C + 1e-12).all()


def summarize(frame):
    errors = frame.copy()
    for col in METHODS:
        errors[col] = abs(frame[col] - frame[col[-1]]) * 1e6
    rows = []
    for subset, lo in [('1-6', 1), ('5-6', 5)]:
        for n in SIZES:
            panel = errors[(errors.block >= lo) & (errors.n == n)]
            blocks = panel.groupby(['control','bank','block'])
            assert len(blocks) == 2*7*(7-lo) and (blocks.size() == 24).all()
            means = blocks[METHODS].mean().groupby(level=[0,1]).mean().groupby(level=0).mean()
            row = dict(references=subset, draws=n)
            for control in ['real','groups']:
                for col in METHODS:
                    if control == 'groups' and col.endswith('_J'):
                        continue
                    row[control+'_'+col] = means.at[control, col]
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    folder = Path(sys.argv[1]).resolve()
    data = pd.DataFrame(reports(folder))
    validate(data, folder)
    report = summarize(data)
    print(report.round(3).to_string(index=False))
    report.to_csv('joint_budgets.csv', index=False, float_format='%.9f')
