"""Standalone scoring with either one pair or three independent pair/frame tuples."""
import numpy as np
from scipy.special import gammaincc
from pooled import pooled, mixed, exact, init
from rule import predict

_setup=False
def score_trials(trials):
    global _setup
    if not _setup:
        init()
        _setup=True
    k=len(trials)
    if k not in (1,3,9):raise ValueError("Supply 1, 3 or 9 independent trials")
    if any(f is None or f.get('H',0)<=0 for _,f in trials):
        raise ValueError("No conditional draws in at least one trial. Report unavailable.")
    z=pooled([(None,None,None,None,a,b,None) for a,b in trials])
    pv=[mixed.single(a,b)['pstar'] for a,b in trials]
    pval=float(gammaincc(k,-np.log(np.clip(pv,1.e-200,1.)).sum()))
    h=np.mean([f['H'] for a,f in trials])
    # Exactly the same decision rule as in the bulk computation. No truth labels needed.
    import pandas as pd
    s=pd.DataFrame([{**z,'pval':pval,'passed':pval<=.05/exact.FAMILY,'H':h,'old_raw':0.,'raw':0.}])
    o=predict(s).iloc[0]
    return dict(C=float(o.combined),before_guard=float(o.combined_raw),half=float(o.poolhalf),
                passed=bool(o.passed),p=pval,capacity=float(h),draws_per_side=k*48)

