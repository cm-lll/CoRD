"""Compare all histograms against fresh ESU enumeration from anonymized integer edges."""
import json, hashlib, gzip, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
if __package__:from . import compare
else:import compare
D=compare.g.D
def run(k):
    src=D/'graphs'/(k['name']+'.txt')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==k['sha']
    ref=json.loads(gzip.decompress((D/'laws'/(k['name']+'.json.gz')).read_bytes()))
    z,_=compare.law(src,D/'census')
    assert ref['sha']==k['sha'] and all({compare.g.p.code(a):b for a,b in hist.items()}==ref['laws'][str(n)] for n,hist in z.items())
    return 1
if __name__=='__main__':
    items=json.loads((D/'census.json').read_text())
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 4) as ex:
        assert sum(ex.map(run,items))==262
    print('All 262 graph histograms matched at sizes 3, 4, 5 and 6')
