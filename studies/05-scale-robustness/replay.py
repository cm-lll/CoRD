"""Offline replay for new checks."""
from pathlib import Path
import sys,os,subprocess as sp,hashlib
home=Path(__file__).resolve().parent
os.chdir(home)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
for line in Path('SHA256SUMS').read_text().splitlines():
    h,f=line.split('  ',1)
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
for sc in ('summary.py','common.py','validation.py'):
    sp.run([sys.executable,'-B',sc],check=True)
print('PASS: scalability, deletion, common weights, fixed-budget counts and conditional model.')

