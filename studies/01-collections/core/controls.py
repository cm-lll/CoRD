import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .splits import CV,Y

def logit_readout(x,y,test):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=600,tol=1e-10))
    model.fit(x,y)
    return model.predict_proba(test)[:,1]

def pool(count_oof, count_held, trace):
    base_oof = np.empty(96)
    for (_, val), p in zip(CV, trace["fold_prob"]):
        base_oof[val] = p
    def loss(w):
        p = w * base_oof + (1-w) * count_oof
        return -np.log(np.where(Y, p, 1-p)+1e-12).sum() - np.log(w*(1-w))
    opt = minimize_scalar(loss, bounds=(1e-5, 1-1e-5), method="bounded")
    assert opt.success
    w = opt.x
    return w*np.array(trace["holdout"]) + (1-w)*count_held, w


def fit_predict(x, y, test):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1., solver="lbfgs",
                                                               max_iter=1500, tol=1e-9))
    model.fit(x, y)
    return model.predict_proba(test)[:,1]

def paired_readout(q, r, fit, held, raw_trace):
    x = np.column_stack((q, q-r))
    train = x[fit]
    oof = np.empty(len(Y))
    raw_oof = np.empty_like(oof)
    for (tr, val), p in zip(CV, raw_trace["fold_prob"]):
        oof[val] = fit_predict(train[tr], Y[tr], train[val])
        raw_oof[val] = p
    full = fit_predict(train, Y, x[held])

    def loss(w):
        probs = w*raw_oof + (1-w)*oof
        return -np.log(np.where(Y, probs, 1-probs)+1e-12).sum() - np.log(w*(1-w))

    w = minimize_scalar(loss, bounds=(1e-5,1-1e-5), method="bounded").x
    pooled = w*np.array(raw_trace["holdout"]) + (1-w)*full
    return full, pooled, w
