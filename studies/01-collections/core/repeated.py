import numpy as np
from scipy.special import expit,logit,logsumexp
from scipy.optimize import minimize
from .splits import FIT,HELD,CV,Y
from .controls import logit_readout

def replay_score(hits_real,hits_gen,nreal,ngen,fit,held,y):
    a=(hits_real+.5)/(nreal+1)
    b=(hits_gen+.5)/(ngen+1)
    prob=a/(a+b)
    w=np.arange(33)/32
    grid=.5+(prob[:,None]-.5)*w
    rewarded=np.where(y[:,None],grid[fit],1-grid[fit])
    prior=np.r_[.5,np.full(32,.5/32)]
    evidence=np.log(rewarded).sum(0)+np.log(prior)
    weights=np.exp(evidence-logsumexp(evidence))
    control=np.column_stack((np.log(a),np.log(b)))
    return grid[held]@weights,logit_readout(control[fit],y,control[held])

def count_inputs(counts):
    a,b=counts.astype(float)
    def fit_predict(train, test, y):
        return replay_score(a,b,128,128,train,test,y)
    ratio, logistic = np.empty(96), np.empty(96)
    for tr,va in CV:
        ratio[va],logistic[va]=fit_predict(FIT[tr],FIT[va],Y[tr])
    held_ratio,held_logistic=fit_predict(FIT,HELD,Y)
    uncertainty=1/(1+np.minimum(a,b))
    return (uncertainty[FIT],ratio,logistic),(uncertainty[HELD],held_ratio,held_logistic)

def odds(p):
    return np.clip(logit(np.clip(p,1e-10,1-1e-10)), -10, 10)

def features(counts,bg,local):
    u,ratio,disc=counts
    base=odds(disc)
    delta=odds(ratio)-base
    return base,np.column_stack([(1-u)*delta,u*delta,odds(bg),u*odds(local)])

def predict(inputs, bg, local):
    base,x=features(inputs[0],bg[0],local[0])
    target=np.array([1.,0.,0.,0.])
    def objective(w):
        z=base+x@w
        penalty=w-target
        val=np.sum(np.logaddexp(0,z)-Y*z)+.5*penalty@penalty
        return val, x.T@(expit(z)-Y)+penalty
    opt=minimize(objective,target,jac=True,method="L-BFGS-B",bounds=[(0,1)]*4)
    if not opt.success:
        raise RuntimeError(opt.message)
    base,x=features(inputs[1],bg[1],local[1])
    return expit(base+x@opt.x),opt.x
