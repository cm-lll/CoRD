"""Seven-bank evaluation. No labels, full laws, bank or graph keys at scoring time."""
import numpy as np
from scipy.special import rel_entr, entr
from develop import mixed, wedge, exact

def correction(groups, H):
    # One component per legal arrangement. Repeated slots have already been pooled.
    n,pi,u,x,y=[np.concatenate(parts) for parts in zip(*(
        (np.full(len(a),m),np.full(len(a),prior),a,b/m,c/m)
        for m,prior,a,b,c,_ in groups))]
    wt=n/48.
    assert sum(g[0] for g in groups)==48 and min(n)>=8 and np.all((0<pi)&(pi<1))
    def norm2(z):return wt@(z*z)
    def noise(z):return max(wt@(z*(1-z)/(n-1)),1e-10)
    vx,vy=noise(x),noise(y)
    dx,dy=x-u,y-u
    b=norm2(dx)
    beta=float(np.clip(wt@(dx*dy)/(b+vx),0.,1.))
    def model(a,t,r):
        px=u+(b/(b+a*vx))*dx
        q0=u+r*(px-u)
        d=norm2(y-q0)
        amp=d/(d+t*vy)
        q=q0+amp*(y-q0)
        mix=pi*px+(1-pi)*q
        div=(pi*rel_entr(px,mix)+(1-pi)*rel_entr(q,mix))/(entr(pi)+entr(1-pi))
        return float(np.clip(H*(wt@div),0,H)),amp
    est,amp=model(.5,4.,beta)
    return est,model(.5,4.,0.)[0],model(.5,.5,beta)[0],beta,amp

def score(pair,frame):
    old=mixed.single(pair,frame)
    H=frame['H']
    alt,disjoint,symmetric,beta,amp=correction(list(wedge.cells(pair,frame)),H)
    passed=old['pstar']<=.05/exact.FAMILY
    guard=lambda a:float(a if passed else min(.05,a))
    base=old['mix_raw']
    raw=(base+alt)*.5
    result=dict(half=old['half'],direct=old['direct'],old=old['new'],old_raw=base,
                improved=guard(raw),raw=raw,guard_half=guard(old['half']),
                component=guard(alt),no_common=guard(.5*(base+disjoint)),
                equal_penalty=guard(.5*(base+symmetric)),pstar=old['pstar'],
                beta=beta,amp=amp,H=H)
    assert 0<=result['improved']<=H+1e-12 and guard(base)==old['new']
    return result
