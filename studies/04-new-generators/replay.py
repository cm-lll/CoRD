from pathlib import Path
import sys,subprocess,os,hashlib
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent
os.chdir(here)
for s in Path('SHA256SUMS').read_text().splitlines():
    h,k=s.split('  ',1)
    assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h,k
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
for sc in ['verify.py','conditional.py','report.py']:
    subprocess.run([sys.executable,'-B',sc]+(['recomputed'] if sc=='report.py' else []), check=True)
for g in Path('recomputed').glob('*.csv'):
    a,b=pd.read_csv(g.name),pd.read_csv(g)
    pd.testing.assert_frame_equal(a,b,check_exact=False,check_dtype=False,rtol=1e-9,atol=1e-11)
print('PASS: all cross-generator summary files.')

