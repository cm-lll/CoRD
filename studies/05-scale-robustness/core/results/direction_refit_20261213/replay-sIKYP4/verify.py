"""Blind scoring on archived draws, then join the scores to ground truth."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
if __package__:
    from . import cases, partial, model, proposal, shared
    from research_branches.shape_allocation_20261213 import measure,estimator,projected
else:
    import cases, partial, model, measure,estimator,projected,proposal,shared
p=cases.p
D=cases.D
FAST=shared.METHODS+['candidate','new','independent','full','projected','sec','poly','quad','no_head','no_tie','anchor_only','flat_anchor','split','slope','raw']
REF=['pgd','rebase','counts','direct']
def compute(z,fine,bank):
    if z is None:return {m:0. for m in FAST+['new_raw','independent_raw','full_raw','check']}
    pair,f=z
    x=estimator.read(pair,f,True,True)
    y=projected.project(pair,f,False)
    limits=.05 if x['poly_p']>.001 else 1.
    m=partial.score(pair,f)
    scores={}
    for k,n in [('both_half','new'),('both_none','independent'),('all','full')]:
        assert -1e-10<=m[k]<=f['H']+1e-10
        scores[n+'_raw']=m[k]
        scores[n]=min(m[k],limits)
    if fine:scores['check']=partial.score(pair,f,16)['both_half']
    return dict(**scores,**x,**y,**shared.estimate(pair,f,x["poly_p"],bank,fine),**proposal.assess(pair,f,x['poly_p'],scores['new_raw']))
def one(b,rounds):
    arrays=p.load(D/'sample'/b/'inputs.json');frame=p.load(D/'sample'/b/'frame.json')
    out=[]
    if rounds==0:
        for tag,x in arrays.items():
            out.append(dict(tag=tag,draw_sha=p.digest(x),trial=0,**compute((x,frame[tag]),True,b)))
        return out
    for tag,row,stuff in cases.designs(b):
        if stuff is None:continue
        for i in range(rounds+1):
            z=cases.draw(tag,stuff,i)
            if i==0:
                if z is None:assert tag not in arrays
                else:assert z[0]==arrays[tag] and z[1]==frame[tag]
                continue
            out.append(dict(tag=tag,draw_sha=p.digest(z[0] if z else None),trial=i,**compute(z,False,b)))
    return out
def other(b):
    measure.A=D/'sample'
    return measure.other(b)
def run(action):
    with ProcessPoolExecutor(7) as w:
        if action=='other':v=pd.concat(w.map(other,cases.BANKS),ignore_index=True)
        else:
            rounds=0 if action=='first' else 8
            v=pd.DataFrame(x for xs in w.map(one,cases.BANKS,[rounds]*7) for x in xs)
    return v
def main():
    k=sys.argv[1]
    assert k in ('first','other','repeat')
    data=run(k)
    data.to_csv(D/(k+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=1))
    print(k,len(data),flush=True)
if __name__=='__main__':main()
