from pathlib import Path
import os,sys,subprocess as sp,hashlib
base=Path(__file__).resolve().parent
os.chdir(base)
for line in Path('SHA256SUMS').read_text().splitlines():
    h,k=line.split('  ',1)
    if not k.endswith('.csv'):
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h,k
for k in ('audit','cost','hgen','validate'):
    sp.run([sys.executable,'-B','research_branches/review_checks_20261213/'+k+'.py'],check=True)
print('PASS')

