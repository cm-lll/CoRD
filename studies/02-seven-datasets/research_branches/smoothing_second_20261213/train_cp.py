"""New CP outputs and graph permutations; no access to estimates."""
from pathlib import Path
import os,json,subprocess,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from research_branches.pooled_contrast_20261213 import sources as s
from research_branches.js_transfer_20261212 import train as tr
from research_branches.graph_holdout_20261213 import collect
from research_branches.scale_transfer_20261213 import census
import numpy as np
D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
BASE=645000
def job(arg):
    bank,j,i=arg
    name=s.old.key(bank,j)
    rec=tr.train((name,BASE+i))
    p=D/'training'/name/'cp'/str(BASE+i)/'sample_0.npz'
    assert s.old.sha(p)==rec['sha'][p.name]
    g=s.graph(name)
    perm=collect.shuffle(g,True,[12131906,s.BANKS.index(bank),j,i])
    with np.load(p) as z:graph=(z['types'],z['schema'],z['edges'].T,z['relations']-1)
    for label,(t,sch,e,r) in [('cp',graph),('perm',perm)]:
        assert np.array_equal(g[0],t) and np.array_equal(g[1],sch)
        assert np.array_equal(np.sort(t[e],axis=1),sch[r]) and len(t)==192 and len(r)==len(e)
        obj=census.encode(t,e,r)
        f=D/'graphs'/f'{bank}-{j}-{label}_{i}.txt'
        f.write_text(obj)
    return rec
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert subprocess.check_output(['git','-C',str(tr.SRC),'rev-parse','HEAD'],text=True).strip()=='524bcf77fcf06583984f7b15c501f6883cdb455c'
    assert not subprocess.check_output(['git','-C',str(tr.SRC),'diff','HEAD','--','ggan'])
    tr.torch.set_num_threads(1)
    tr.OUT=D/'training';tr.BANKS=s.LABELS;tr.graph=s.graph
    (D/'graphs').mkdir(exist_ok=True,parents=True)
    prior={z['seed'] for folder in D.parent.glob('*_20261213') if folder!=D and (folder/'receipts.json').exists() for z in s.old.load(folder/'receipts.json') if 'seed' in z}
    seeds={1212300+100*l+BASE+i for l in range(len(s.LABELS)) for i in range(2)}
    assert len(seeds)==84 and not prior&seeds
    jobs=[(b,j,i) for j in range(1,7) for i in range(2) for b in ['MovieLens','PubMed','ACM','LastFM','IMDB','Hetionet','DBLP']]
    records=[]
    with ProcessPoolExecutor(16) as pool:
        for v in as_completed(pool.submit(job,r) for r in jobs):
            rec=v.result();records.append(rec)
            print(len(records),rec['bank'],rec['index'],rec['edges'],flush=True)
    assert {r['seed'] for r in records}==seeds
    (D/'receipts.json').write_text(json.dumps(records,indent=1))
if __name__=='__main__':run()
