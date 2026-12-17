# Standalone frozen scoring functions extracted from the project
import json,math
from hashlib import sha256
from dataclasses import dataclass
from collections import Counter
from scipy.special import comb
from functools import lru_cache
import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy.special import rel_entr,expit,logsumexp,xlogy
from score import form,u_law
LOG2=L2=np.log(2.)
EPS=1.e-10
NODES=32
STRENGTH=np.r_[0.,(1.-np.cos(np.pi*(np.arange(NODES)+.5)/NODES))/2]
LOG_WEIGHT=np.log(np.r_[.5,np.full(NODES,.5/NODES)])
N=48
N_PERM=4095
ALPHA=.05/18
Y=np.repeat([0,1],48)
LABEL_SIGNS=2*Y-1
U=16
R=8
ORDER=['poly','occupancy','quadratic','plugin','poly12']
# scjs_validation_20261211/estimator.py
@lru_cache(maxsize=None)
def graph_family(key):
    fields = tuple(map(int, key.split(',')))
    assert len(fields) == 15
    return tuple(sorted(set(fields[5:]) - {0}))

def js(p, q):
    mid = (p+q)/2
    value = 0.
    for side in (p, q):
        active = side > 0
        value += np.dot(side[active], np.log2(side[active]/mid[active]))/2
    return float(value)


# hgen_local_null_20261211/rule.py
@lru_cache(maxsize=1)
def random_partitions():
    rng=np.random.default_rng(61211611)
    indices=np.argsort(rng.random((N_PERM,2*N)),axis=1)[:,:N]
    signs=np.full((N_PERM,2*N),-1.,dtype=float)
    np.put_along_axis(signs,indices,1.,axis=1)
    return signs


# hgen_weak_readout_20261212/data.py
def digest(pair):
    return sha256(json.dumps(pair, separators=(',', ':')).encode()).hexdigest()


# hgen_learned_direction_20261212/direction.py
def contrast(values):
    """Reuse the archive's balanced random splits and tie-inclusive two-sided rule."""
    values = np.asarray(values)
    if values.shape!=(2,48) or not np.isfinite(values).all():
        raise ValueError('Invalid 48+48 score array')
    ordered = np.sort(values.ravel())
    signed = values[0].mean()-values[1].mean()
    random = random_partitions()@ordered/48
    p = (1+np.count_nonzero(np.abs(random)>=abs(signed)-1e-12))/(len(random)+1)
    return {'p':float(p),'signed':float(signed),'passed':bool(p<=ALPHA)}


# js_recovery_audit_20261211/run.py
def empirical(counts):
    """Equal-source JS. Rows sum to the same number within each query."""
    totals = counts.sum(axis=1)
    n = counts.sum(axis=2, keepdims=True)
    assert (n[:, 0] == n[:, 1]).all() and (n > 0).all()
    ratio = np.divide(2 * counts, totals[:, None], where=counts > 0,
                      out=np.ones(counts.shape, float))
    return ((counts / n) * np.log2(ratio)).sum(axis=(1, 2)) / 2

def histogram(x, size):
    batch, sides, k = x.shape
    offset = size * np.arange(batch * sides).reshape(batch, sides, 1)
    return np.bincount((x + offset).ravel(), minlength=batch*sides*size).reshape(batch, sides, size)

def multiscale(x, size):
    first, second = np.split(x, 2, axis=2)
    left, right = histogram(first, size), histogram(second, size)
    full = empirical(left + right)
    return full, 2 * full - (empirical(left) + empirical(right)) / 2

def estimates(x, families):
    """Independent halves choose which outcomes are resolved individually."""
    size = len(families)
    raw, corrected = multiscale(x, size)
    halves = np.split(x, 2, axis=2)
    coarse_raw, coarse_corrected = [], []
    for discovery, evaluation in (halves, halves[::-1]):
        resolved = histogram(discovery, size).sum(axis=1) >= 2
        mapping = np.where(resolved, np.arange(size), size + families)
        encoded = mapping[np.arange(len(x))[:, None, None], evaluation]
        plain, adjusted = multiscale(encoded, size + max(families) + 1)
        coarse_raw.append(plain)
        coarse_corrected.append(adjusted)
    return {name: float(values.mean()) for name, values in
            [('raw', raw), ('corrected', corrected), ('coarse_raw', np.asarray(coarse_raw)),
             ('combined', np.asarray(coarse_corrected))]}

def local_estimates(sample):
    symbols, codes = np.unique(sample, return_inverse=True)
    families = [graph_family(k) for k in symbols]
    ids = {f: i for i, f in enumerate(sorted(set(families)))}
    x = codes.reshape(1, 2, -1)
    return estimates(x, np.array([ids[f] for f in families]))


# hgen_js_components_20261212/estimator.py
def entropy(p):
    p = np.clip(p, 0, 1)
    return -(xlogy(p, p) + xlogy(1-p, 1-p)) / np.log(2)

def masses(a, b):
    return js(a / a.sum(), b / b.sum())

def codes(keys):
    families = [graph_family(k) for k in keys]
    mapping = {f:i for i, f in enumerate(sorted(set(families)))}
    return np.array([mapping[f] for f in families])

class History:
    def __init__(self, historical_pairs):
        observations = np.concatenate(historical_pairs, axis=1)
        if observations.shape != (2, 192):
            raise ValueError('Expected four historical training blocks per bank')
        self.key = [Counter(side) for side in observations]
        self.family = [Counter(map(graph_family, side)) for side in observations]

    def ratios(self, keys):
        def ratio(counts, token):
            return (counts[1][token] + .5) / (counts[0][token] + .5)
        return (np.array([ratio(self.family, graph_family(k)) for k in keys]),
                np.array([ratio(self.key, k) for k in keys]))

def anchored_probabilities(log_odds, target):
    """Choose one intercept per candidate strength to match the group source fraction."""
    if target == 0 or target == 1:
        return np.full_like(log_odds, target)
    if log_odds.shape[1] == 1 or np.all(log_odds == log_odds[:, :1]):
        return np.full_like(log_odds, target)
    intercept = np.log(target / (1 - target))
    lo = intercept - log_odds.max(axis=1)
    hi = intercept - log_odds.min(axis=1)
    for _ in range(36):
        mid = (lo + hi) / 2
        small = expit(log_odds + mid[:, None]).mean(axis=1) < target
        lo = np.where(small, mid, lo)
        hi = np.where(small, hi, mid)
    prediction = expit(log_odds + ((lo + hi)/2)[:, None])
    np.testing.assert_allclose(prediction.mean(axis=1), target, atol=1e-9, rtol=0)
    return prediction

def estimate_axis(ratios, labels, group, output_target=None):
    log_odds = np.log1p(STRENGTH[:, None] * (ratios[None, :] - 1))
    query_prob = np.empty_like(log_odds)
    log_likelihood = np.zeros(len(STRENGTH))
    for f in np.unique(group):
        select = group == f
        values = labels[select]
        fraction = values.mean()
        pred = anchored_probabilities(log_odds[:, select], fraction)
        log_likelihood += np.log(np.clip(np.where(values, pred, 1-pred), EPS, 1)).sum(axis=1)
        query_prob[:, select] = (pred if output_target is None else
                                 anchored_probabilities(log_odds[:, select], output_target[f]))
    weights = LOG_WEIGHT + log_likelihood
    weights = np.exp(weights - logsumexp(weights))
    return weights @ query_prob, weights @ STRENGTH

@dataclass(frozen=True)
class Parts:
    between: float
    within: float

    @property
    def total(self):
        return self.between + self.within

def direct_counts(keys, labels, families):
    def split(ids):
        sides = [np.bincount(ids[labels==y], minlength=ids.max()+1) for y in (0, 1)]
        return masses(*sides)
    between = split(families)
    total = split(np.unique(keys, return_inverse=True)[1])
    return Parts(between, max(0., total-between))

def pgd_log_parts(generated, labels, families):
    counts = np.bincount(families)
    grouped = (np.bincount(families, weights=generated) / counts)[families]
    def score(p):
        return 1 + np.log2(np.clip(np.where(labels, p, 1-p), EPS, 1)).mean()
    signed_total, signed_between = score(generated), score(grouped)
    total = np.clip(signed_total, 0, 1)
    between = np.clip(signed_between, 0, total)
    return Parts(between, total-between), signed_total, signed_between

def allocate(parts, total, direct):
    share = (parts.between / parts.total if parts.total > 1e-12 else
             direct.between/direct.total if direct.total > 1e-12 else .5)
    return Parts(total * share, total * (1-share))

def compare_axes(group_ratio, fine_ratio, labels, families, direct, passed, old_amplitude):
    group_prob, family_strength = estimate_axis(group_ratio, labels, np.zeros_like(families))
    counts = np.bincount(families)
    group_means = np.bincount(families, weights=group_prob) / counts
    within_prob, within_strength = estimate_axis(fine_ratio/group_ratio, labels, families, group_means)
    grouped_entropy = np.mean(entropy(group_means[families]))
    parts = Parts(max(0., 1-grouped_entropy), max(0., grouped_entropy-entropy(within_prob).mean()))
    np.testing.assert_allclose(parts.total, 1-entropy(within_prob).mean(), atol=1e-9)
    final = allocate(parts, old_amplitude, direct) if passed else parts
    return final, parts, (family_strength, within_strength)


# hgen_js_components_20261212/explore.py
def projected_js(correlation):
    corrected = np.maximum(0., np.maximum(correlation, 0.)**2 - 1/(len(Y)-1))
    return 1. - entropy((1.+np.sqrt(corrected))/2)

def standardize(scores):
    centered = scores - scores.mean()
    sigma = np.sqrt(np.mean(centered**2))
    return centered / sigma if sigma > 1e-12 else np.zeros_like(scores)

def combine(scores, logged, shape, amplitude, passed):
    strong = passed and logged.total > 0.
    correlation = np.mean(standardize(scores)*LABEL_SIGNS)
    if strong:
        final = allocate(Parts(logged.between, shape.within), amplitude, shape)
        original_share = allocate(shape, amplitude, shape)
    elif shape.total>1e-12:
        final = allocate(shape, projected_js(correlation), shape)
        original_share = final
    else:
        final = original_share = Parts(0., 0.)
    return final, original_share, strong, correlation


# js_transfer_20261212/score.py
def compute(hist,pair,saved):
    assert digest(pair)==saved['draw_sha']
    assert np.shape(pair)==(2,48)
    keys=np.asarray(pair).ravel()
    groups=codes(keys)
    q=1.-np.asarray(saved['probabilities'],float).ravel()
    assert q.shape==(96,) and np.isfinite(q).all() and q.min()>=0 and q.max()<=1
    gate=saved['passed']
    grp,ratio=hist.ratios(keys)
    counts=ratio/(1+ratio)
    count_gate=contrast((1-2*counts).reshape(2,48))['passed']
    pgd_odds=np.clip(q,EPS,1.)/np.clip(1-q,EPS,1.)
    direct=direct_counts(keys,Y,groups)
    multiscale=local_estimates(np.asarray(pair))
    np.testing.assert_allclose(direct.total,multiscale['raw'],atol=1e-12,rtol=0)
    amp=float(np.clip(multiscale['combined'],0,1))
    pgd,signed,_=pgd_log_parts(q,Y,groups)
    previous,shape,_=compare_axes(grp,pgd_odds,Y,groups,direct,gate,amp)
    revised,unmodified,strong,r=combine(q,pgd,shape,amp,gate)
    cnt_pgd=pgd_log_parts(counts,Y,groups)[0]
    original_count,cshape,_=compare_axes(grp,ratio,Y,groups,direct,count_gate,amp)
    count_result=combine(counts,cnt_pgd,cshape,amp,count_gate)[0]
    proportional=(Parts(revised.total*pgd.between/pgd.total,revised.total*pgd.within/pgd.total)
                  if pgd.total>0 else None)
    methods=dict(frozen=revised,pgd=pgd,direct=direct,counts=count_result,
                 same_total=proportional,previous=previous,previous_share=unmodified,
                 orig_counts=original_count,shape=shape)
    info=dict(draw_sha=saved['draw_sha'],pgd_gate=gate,count_gate=count_gate,
              strong=strong,correlation=r,amplitude=amp,pgd_raw=signed,
              distinct=len(set(keys)),observed_groups=len(np.unique(groups)))
    for name,parts in methods.items():
        if parts:
            assert 0<=parts.between and 0<=parts.within and parts.total<=1+1e-10
        for k,m in zip('BWJ',['between','within','total']):
            info[name+'_'+k]=getattr(parts,m) if parts else np.nan
    return info


# shared_risk_20261212/polynomial.py
@lru_cache(None)
def coeff(n=R):
    # T_n(1-2x). Remainder = [1-T_n(1-2x)]/(2 n^2 x).
    u=Poly([1,-2])
    f,g=Poly([1]),u
    for _ in range(n-1):f,g=g,2*u*g-f
    assert g.coef[0]==1 and g.coef[1]==-2*n*n
    return np.array([0,0]+[g.coef[j]/(2*n*n*j*(j-1)*L2) for j in range(2,n+1)])

@lru_cache(None)
def grid(n=R):
    a=np.array([[comb(i,k)/comb(n,k) for k in range(n+1)] for i in range(n+1)])
    return a


# shared_risk_20261212/estimate16.py
def tables(pi):
    a=grid(U)
    p=np.arange(U+1)[:,None]/U
    q=p.T
    m=pi*p+(1-pi)*q
    plugin=(pi*rel_entr(p,m)+(1-pi)*rel_entr(q,m))/LOG2
    out=np.zeros((5,U+1,U+1))
    out[3]=plugin
    for k in range(2,U+1):
        j=np.arange(k+1)
        t=comb(k,j)*pi**j*(1-pi)**(k-j)
        def gap(A):
            return pi*A[:,k,None]+(1-pi)*A[None,:,k]-(A[:,:k+1]*t)@A[:,k::-1].T
        v=gap(a)
        if k<=8:out[0]+=coeff(8)[k]*v
        if k<=12:out[4]+=coeff(12)[k]*v
        if k==2:out[2]=v/LOG2
        out[1]+=gap(a[::-1])/(k*(k-1)*LOG2)
    out[:,0,0]=0
    return out/(-pi*np.log2(pi)-(1-pi)*np.log2(1-pi))

def masks16():
    perm=np.random.default_rng(12130463).integers(0,2,size=(48,2000))
    perm[:,0]=1
    return perm

def row(pair,fr,rand):
    keys,c=np.unique(pair,return_inverse=True)
    c=c.reshape(2,48)
    score=np.zeros((2000,len(ORDER)))
    for j,pi in enumerate(fr['pi']):
        sl=slice(j*U,(j+1)*U)
        tab=tables(pi)
        perm=rand[sl]
        t=c[:,sl]
        z=np.unique(t)
        v=(z[:,None,None]==t).astype(float)
        # Swapping each independently drawn equal-F pair preserves the within-F null.
        ix=(v[:,0]@perm+v[:,1]@(1-perm)).astype(int)
        iy=v.sum((1,2)).astype(int)[:,None]-ix
        score+=tab[:,ix,iy].sum(1).T
    score*=fr['H']/3
    result=dict(draw_sha=digest(pair),H=fr['H'])
    for m,u in zip(ORDER,score.T):
        result[m+'_raw']=u[0]
        result[m+'_W']=np.clip(u[0],0,fr['H'])
        result[m+'_p']=np.mean(u>=u[0]-1e-10)
    return result


# graph_holdout_20261213/small.py
def secants(pair,fr,rand):
    v=np.zeros(2000)
    for i,pi in enumerate(fr['pi']):
        sl=slice(i*16,(i+1)*16)
        data=np.asarray(pair)[:,sl]
        levels,c=np.unique(data,return_inverse=True)
        c=c.reshape(2,16)
        a=form(tuple(map(int,levels[0].split(','))))
        null=u_law(a)
        prob=np.array([null[tuple(map(int,k.split(',')))] for k in levels])
        e=-pi*np.log2(pi)-(1-pi)*np.log2(1-pi)
        x=np.arange(16)[:,None]/15.
        m=pi*x+(1-pi)*prob
        j=(pi*rel_entr(x,m)+(1-pi)*rel_entr(prob,m))/(np.log(2)*e)
        # index j is occupancy among the other 15 true draws.
        table=np.divide(j,x-prob,out=np.zeros_like(j),where=abs(x-prob)>1e-12)
        mask=rand[sl]
        ix=(np.arange(len(levels))[:,None,None]==c[None,:,:]).astype(float)
        counts=(ix[:,0]@mask+ix[:,1]@(1-mask)).astype(int)
        tot=ix.sum((1,2))[:,None].astype(int)
        # If position is a P hit, remove it; coincident Q hit cancels.
        both=(ix[:,0]*ix[:,1]).sum(1)[:,None].astype(int)
        col=np.arange(len(levels))[:,None]
        s=(counts-both)*table[np.maximum(0,counts-1),col]-(tot-counts-both)*table[np.minimum(15,counts),col]
        v+=s.sum(axis=0)*fr['H']/48
    raw=float(v[0]);p=float(np.mean(v>=raw-1e-10))
    return dict(sec_raw=raw,sec_p=p,sec=float(np.clip(raw,0.,fr['H'])),
                protected=float(np.clip(raw,0.,fr['H'] if p<=.001 else min(.05,fr['H']))))


