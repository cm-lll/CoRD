"""Second, separately frozen study. All scores in bits."""
import numpy as np

def predict(t):
    e=(t.bx+t.by-2*t.common).clip(lower=0)
    w=e/(e+4*(t.vx+t.vy))
    c=(2*t.common/(t.bx+t.by+1e-16)).clip(0.,1.)
    a=w+(1-w)*c
    d=.5*w**2
    t['combined_raw']=(1-a)*t.U+(a-d)*t.poolhalf+d*t.fd
    assert (a>=d).all() and (a<=1+1e-12).all()
    guard=lambda v: np.where(t.passed,v,np.minimum(.05,v))
    t['combined']=guard(t.combined_raw)
    t['Fguard']=guard(t.poolhalf)
    t['predecessor']=guard(t.old_raw)
    t['first_model']=guard(t.raw)
    t['no_empirical']=guard((1-a)*t.U+a*t.poolhalf)
    t['no_share']=guard((1-w)*t.U+(w-d)*t.poolhalf+d*t.fd)
    t['fixed_blend']=guard(.5*(t.U+t.poolhalf))
    t['only_orbit']=guard(t.U)
    t['w']=w;t['c']=c
    assert (t.combined_raw<=t.H+1e-12).all() and (t.combined_raw>=-1e-12).all()
    return t
