"""Verify the frozen model and conditional counts in each report from the archived 48+48 samples."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,os,gzip,json
home=Path(__file__).resolve().parent
D=home if (home/'runs').exists() else home.parents[1]/'results'/home.name
src=home/'core'/'research_branches' if (home/'core').exists() else home.parent
sys.path.insert(0,str(src/'smoothing_second_20261213'))
from standalone import score_trials,pooled,init
import standalone
def setup():
    init();standalone._setup=True
def check(f):
    d=json.loads(gzip.decompress(f.read_bytes()))
    err=0.
    for report in d['rows']:
        for target in ['obs','matched']:
            item=report[target];z=item['trials']
            assert len(z)==3
            q=score_trials(z);p=pooled([(None,None,None,None,a,b,None) for a,b in z])
            err=max(err,abs(item['combined']-q['C']),abs(item['raw']-q['before_guard']),abs(item['half']-q['half']),abs(item['direct']-p['fd']))
    assert err<1e-10,(f,err)
    return err
if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','4')),initializer=setup) as pool:
        vals=list(pool.map(check,sorted((D/'runs').glob('*.gz'))))
        assert len(vals)==420
    print('PASS: 2520 conditional reports',max(vals))
