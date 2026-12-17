"""Compute local held-out log scores with the same clamping as the frozen implementation."""
from types import SimpleNamespace
import numpy as np
def pgd_log_parts(p,labels,groups):
    means=(np.bincount(groups,weights=p)/np.bincount(groups))[groups]
    def score(q):
        return 1+np.log2(np.clip(np.where(labels,q,1-q),1.e-10,1)).mean()
    full=np.clip(score(p),0,1)
    within=full-np.clip(score(means),0,full)
    return SimpleNamespace(within=within),score(p),score(means)
