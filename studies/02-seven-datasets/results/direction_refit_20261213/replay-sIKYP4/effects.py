"""Post-lock paired effect sizes. Resample base graphs within bank, or HGEN seeds."""
import itertools, numpy as np,pandas as pd
if __package__:from . import tables
else:import tables
D=tables.D
def main():
    data=tables.read(D/'by_block.csv')
    rng=np.random.default_rng(13590)
    rows=[];eps=1.e-10
    for (s,k),d in data.groupby(['scenario','k']):
        banks=list(d.groupby('bank'))
        resamples=[rng.integers(0,len(g),size=(20000,len(g))) for _,g in banks]
        for method in ['pre_amp','half_new','mix_raw','same_sign','no_share','same_rule','new_equal','prev_weighted','strict9','positive_raw','independent_raw','previous','half','half_three','prev_three','no_averaging','no_wedge_test','generated_only','raw_three','symmetric_rb','direct','unprotected']:
            changes=[(g[method+'_mae']-g.new_mae).to_numpy() for _,g in banks]
            avg=np.array([a.mean() for a in changes])
            boot=np.mean([a[z].mean(axis=1) for a,z in zip(changes,resamples)],axis=0)
            lo,hi=np.quantile(boot,[.025,.975])
            flat=np.concatenate(changes)
            row=dict(scenario=s,k=k,comparison=method,gain=avg.mean(),lo=lo,hi=hi,
                     banks=len(banks),banks_won=(avg>eps).sum(),banks_lost=(avg < -eps).sum(),
                     blocks=len(flat),won=(flat>eps).sum(),lost=(flat < -eps).sum())
            if s=='new_PubMed' and k==6:
                y=np.asarray(list(itertools.product([-1,1],repeat=len(flat))))@flat
                row['p_two']=np.mean(abs(y)>=abs(flat.sum())-eps)
            rows.append(row)
    result=pd.DataFrame(rows)
    tables.save(result,'paired')
    print(result.query("scenario=='new_PubMed' and k==6").round(6).to_string(index=False))
    z=tables.read(D/'scores.csv.gz')
    z=z[z.scenario.isin(['weak','tilt']) & z.k.isin([4,5,6])]
    z=z.assign(full=z.C>=.04-1.e-10)
    methods=['half_new','new','previous','half','half_three','direct']
    for m in methods:z[m+'_mae']=(z[m]-z.C).abs()
    y=z.groupby(['scenario','k','full','bank','tag'])[['C']+methods+[m+'_mae' for m in methods]].mean().reset_index()
    q=y.groupby(['scenario','k','full','bank']).mean(numeric_only=True).reset_index()
    t=y.groupby(['scenario','k','full']).size().rename('pairs').reset_index()
    t=t.merge(q.groupby(['scenario','k','full']).bank.nunique().rename('banks').reset_index())
    t=t.merge(q.groupby(['scenario','k','full']).mean(numeric_only=True).reset_index())
    tables.save(t,'attainable')
if __name__=='__main__':main()
