from pathlib import Path
import os,sys,gzip,json,subprocess as sp,hashlib,csv
root=Path(__file__).resolve().parent
arch='architecture_transfer_20261214'
local=not (root/'retained').exists()
D=root.parents[1]/'results'/root.name if local else root
sys.path.insert(0,str((root.parent if local else root/'core'/'research_branches')/'smoothing_second_20261213'))
from standalone import score_trials
def check():
    if local:
        old=D.parent/'review_checks_20261213'/'access'
        graphs=D.parent/arch/'orig'
    else:
        old=D/'legacy'
        graphs=D/'orig'
    rows=[]
    for f in sorted(graphs.glob('*txt')):
        def gen(exe):
            x=sp.check_output([exe,'simple',f,'80489','8192']).split()
            return b' '.join(x[:-1])
        a=gen(old);b=gen(D/'access')
        assert a==b
        rows.append((f.name,hashlib.sha256(a).hexdigest()))
    assert len(rows)==42
    if local:
        with (D/'identity.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['graph','digest']);w.writerows(rows)
    print('Verified same stream for 42 networks')
def repeat():
    err=0;vals=[]
    for f in sorted((D/'conditional').glob('*.gz')):
        row=json.loads(gzip.decompress(f.read_bytes()));assert row['status']=='ok'
        q=score_trials(row['pairs'])
        err=max(err,max(abs(row['scores'][t]-q[t]) for t in q))
        vals.append((row['bank'],row['rep'],row['matched'],sum(sum(s[2] for s in x['stats']) for x in row['info'])))
    assert len(vals)==70 and err<1e-10
    print('Verified conditional reports',len(vals),'max abs err',err)
    print('Highest total proposal count per conditional report', max(vals,key=lambda v:v[-1]))
if __name__=='__main__':
    if local or (D/'legacy').exists():check()
    repeat()
