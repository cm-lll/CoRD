"""Exploratory likelihood ablation: a single unknown sign shared by all groups.
Frozen methods never depend on this audit or on the post-score census.
"""
import sys,json,gzip
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
from scipy.special import logsumexp,softmax
if __package__:from . import scoring,odds,wedge,tables
else:import scoring,odds,wedge,tables
D=tables.D
def shared(data,share,spike):
    el,c,w=data
    prior=np.ones(len(odds.B))/len(odds.B)
    prior[0]=spike
    prior/=prior.sum()
    # Mix global signs by marginal likelihood; private magnitudes remain possible.
    scale=el.max(axis=2)
    a=np.exp(el-scale[:,:,None])
    den=share*a+(1-share)*(a@prior)[:,:,None]
    top=share*a*c+(1-share)*((a*c)@prior)[:,:,None]
    with np.errstate(divide='ignore'):
        post=softmax((np.log(den)+scale[:,:,None]).sum(axis=0)+np.log(prior))
    return float((np.tensordot(w,top/den,axes=1)*post).sum())
def work(src):
    out=[]
    for tag,k,j,pair,fr in json.loads(gzip.decompress(src.read_bytes())):
        g=list(wedge.cells(pair,fr))
        data=odds.kernel(g)
        v,l,m=[fr['H']*shared(data,share,spike) for share,spike in [(.75,0.),(0.,0.),(0.,1.)]]
        out.append((tag,k,j,v,l,m,len(g)))
    return out
def audit(workers):
    with ProcessPoolExecutor(workers,initializer=scoring.infer.setup) as pool:
        vals=[r for a in pool.map(work,sorted((D/'draws').glob('*.json.gz'))) for r in a]
    keys=['tag','k','trial']
    v=pd.DataFrame(vals,columns=keys+['pool','free','spike','draw_groups'])
    t=tables.read(D/'scores.csv.gz').merge(v,on=keys,validate='1:1')
    h,w,q,a,x=t.half,t.weight,t.orient,t.affinity,t.unprotected
    adj=h+(1-a)*(t.pool-t.free)+.5*a*(t.pool-t.spike)
    y=(x+(1-w)*(.5*(1-q)*(t.pool-x)+q*(adj-x))).clip(lower=0,upper=t.H)
    sel=t.draw_groups==1
    assert (y[sel]-t.mix_raw[sel]).abs().max()<1e-10
    t['global_sign']=np.where(t.pstar<=t.threshold,y,np.minimum(.05,y))
    tables.save(t[keys+['draw_groups','global_sign']],'sign_audit')
    t=t.merge(tables.read(D/'exact_slots.csv'),on=keys,validate='1:1')
    t['pattern']=np.select([t.kept<1.e-10, np.minimum(t.pos,t.neg)>=.1*t.kept,t.pos>t.neg],
                        ['no_signal','mixed','mostly_positive'],default='other')
    for c in ['new','global_sign','same_sign','no_share','half_new','previous','prev_weighted']:
        t[c+'_mae']=abs(t.C-t[c])
    t['gain']=t.global_sign_mae-t.new_mae
    t['multi']=(t.draw_groups>1).astype(int)
    cols=['multi','C','kept','gain']+[s for s in t if s.endswith('_mae')]
    a=t.groupby(['scenario','k','pattern','tag'])[cols].mean()
    b=a.groupby(level=[0,1,2])
    tables.save(b.mean().join(b.size().rename('pairs')).reset_index(),'sign_by_direction')
    print(b.mean().join(b.size().rename('pairs')).query("pattern=='mixed' and k in [6,456]").round(6))
if __name__=='__main__':audit(int(sys.argv[1]) if len(sys.argv)>1 else 8)
