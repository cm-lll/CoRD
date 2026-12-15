"""Portable replay. Run from any directory. Requires CPython 3.9+ without -O."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def verify():
    manifest = (HERE / 'SHA256SUMS').read_text().splitlines()
    for entry in manifest:
        h, path = entry.split('  ', 1)
        f = (HERE / path).resolve()
        if HERE not in f.parents or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            raise RuntimeError(f'Unexpected input: {path}')
    print(f'PASS: {len(manifest)} release files match SHA256SUMS.', flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Verify file integrity only.')
    parser.add_argument('--quick', action='store_true', help='Use archived summaries for studies 02–05.')
    parser.add_argument('--workers', type=int, default=2, help='Parallel processes for supported CPU stages.')
    parser.add_argument('--out', type=Path, default=HERE / 'outputs', help='Write CSV files and logs here.')
    args = parser.parse_args()
    if args.workers < 1 or not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        parser.error('Use at least one worker and leave Python assertions enabled.')
    verify()
    if args.check_only:
        return
    out = args.out.resolve()
    if out == HERE or (HERE/'studies') in (out,*out.parents):
        parser.error('Use a dedicated output directory outside studies/.')
    out.mkdir(exist_ok=True,parents=True)
    os.environ.update(WORKERS=str(args.workers), OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
    import tables

    def step(name, folder, script, *extra):
        log = out / (name+'.log')
        print('Running',name,flush=True)
        with log.open('w') as fp:
            task = subprocess.run([sys.executable, '-B', str(script), *map(str,extra)],
                                  cwd=folder, stdout=fp, stderr=subprocess.STDOUT)
        if task.returncode:
            print(log.read_text()[-2500:],file=sys.stderr)
            raise RuntimeError(f'Failed: {name}. See {log}.')

    with tempfile.TemporaryDirectory(prefix='relscope-') as tmp:
        # The historical scripts regenerate some CSV files in place.
        base = Path(tmp) / 'studies'
        shutil.copytree(HERE/'studies', base)
        step('01-controlled', base/'01-collections', 'replay.py')
        if not args.quick:
            folder = base/'02-seven-datasets'
            for key in ('counts','score','report','audit_results'):
                step('02-'+key, folder, 'research_branches/pooled_comparators_20261213/'+key+'.py')
            for part in ('03-counts-and-HGEN','04-new-generators','05-scale-robustness'):
                step(part, base/part, 'replay.py')
        else:
            print('Quick check: using the supplied study 02–05 summaries.',flush=True)
        total = out/'total-local'
        step('total_local',base,HERE/'total_local.py',base/'04-new-generators',total)
        result = tables.tables(base,total,out)
        tables.check(result)
    print('CSV files and logs:',out)


if __name__ == '__main__':
    run()

