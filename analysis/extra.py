from check_proposals import *
sys.path.append(str(Path(sys.argv[2]).parent))
import data
out=[]
for k,f in data.jobs():
    if k=='same' or (k=='multi' and '-gae-' not in f.name):continue
    for meta,i,c,x,y,t in data.multi_data((k,f)):
        if c!='real':continue
        family,bank,block,tag,fit=meta
        ans=new_scores(x,y)
        out.append(dict(family=family,bank=bank,block=block,tag=tag,fit=fit,unit=str(fit) if family=='hgen' else str(block),trial=i,C=t['obs'],J=t['J'],**ans))
v=pd.DataFrame(out)
v.to_csv('extra.csv',index=False)
se={}
for col in ['defaultC','groupC','defaultJ','groupJ','halfJ','oneJ']:
    se[col]=(v[col]-v[col[-1]]).abs().groupby([v.family,v.bank,v.unit]).mean().groupby(level=[0,1]).mean().groupby(level=0).mean()
print(len(v))
print((pd.DataFrame(se)*1e6).round(2).to_string())
