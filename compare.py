"""Score local structure in a pair of undirected typed graphs on Linux."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent/'studies'/'05-scale-robustness'


def validate(file):
    with file.open() as fp:
        n, m = map(int, next(fp).split())
        t = list(map(int, next(fp).split()))
        if not (5 <= n <= 10_000_000 and len(t) == n and 0 <= min(t) <= max(t) < 16):
            raise ValueError('Expected 5 to 10,000,000 nodes with type labels in 0..15.')
        pairs, relations = set(), set()
        for line in fp:
            if not line.strip():
                continue
            a,b,r = map(int, line.split())
            if not (0 <= a < n and 0 <= b < n and a != b and 1 <= r <= 30):
                raise ValueError('Invalid endpoint, loop or relation.')
            key = min(a,b)*n+max(a,b)
            if key in pairs:
                raise ValueError('Only one undirected edge per pair is supported.')
            pairs.add(key)
            relations.add(r)
        if len(pairs) != m or len(relations) < 2:
            raise ValueError('Check the declared edge count and include at least two relations.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graphs', nargs='*', type=Path, help='Reference then generated graph')
    parser.add_argument('--demo', action='store_true', help='Use a synthetic 192-node film graph pair.')
    parser.add_argument('--seed', type=int, default=0, help='Stream identifier')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without Python optimization.')
    if len(args.graphs) != (0 if args.demo else 2):
        parser.error('Use --demo or supply two graph files.')
    if not shutil.which('g++'):
        parser.error('Install g++ with C++17 support.')
    for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[name] = '1'
    sys.path.insert(0,str(SOURCE))
    import stream
    import conditional
    from sources import ring
    from verify import flat, compute
    from forms import cells
    result = dict(seed=args.seed, units='bits', retained_draws_per_side=24576)
    with tempfile.TemporaryDirectory(prefix='film-') as tmp:
        work = Path(tmp)
        graphs = work/'graphs'
        graphs.mkdir()
        stream.D = conditional.D = work
        # The two internal suffixes are filenames used by the scale study.
        # User-supplied graphs are never regenerated, perturbed or fitted.
        name = 'cycle32' if args.demo and args.seed == 0 else f'pair{args.seed}'
        if args.demo:
            with contextlib.redirect_stdout(io.StringIO()):
                ring(graphs,32)
            src = [graphs/f'cycle32-{tag}.txt' for tag in ('ref','bcm')]
        else:
            src = args.graphs
        for file, suffix in zip(src, ('ref','bcm')):
            validate(file)
            target = graphs/f'{name}-{suffix}.txt'
            if file.resolve() != target:
                shutil.copyfile(file, target)
        exe = work/'access'
        subprocess.run(['g++','-std=c++17','-O3',SOURCE/'access_sparse.cpp','-o',exe],check=True)
        # Reuse the same three 8,192-sample streams in the conditional stage.
        tables = []
        for side, suffix in enumerate(('ref','bcm')):
            from collections import Counter
            tab = Counter()
            for t in range(3):
                token = stream.seed(stream.PFX,'frame',name+'-bcm',side,t)
                part, stats = stream.count(exe,graphs/f'{name}-{suffix}.txt',8192,token)
                if stats[1] != 8192:
                    raise RuntimeError('Sampler did not find enough eligible five-node sets.')
                tab.update(part)
            tables.append(tab)
        if not (cells(tables[0]).keys() & cells(tables[1]).keys()):
            result.update(overlap=0, conditional=None, reason='No shared group in the initial samples.',
                          retained={'J':1.,'B':1.,'C':0.,'C_matched':None})
        else:
            for smooth in (False,True):
                j,b,c,matched,overlap = compute(*tables,smooth)
                result['retained_half' if smooth else 'retained_direct'] = {
                    'J': j, 'B': b, 'C': c, 'C_matched': matched}
            result['overlap'] = overlap
            conditional.setup()
            for equal in (0,1):
                conditional.task((name,equal,0))
                saved = stream.load(work/'conditional'/f'{name}-{equal}-0.json.gz')
                score = saved['scores']
                key = 'conditional_matched' if equal else 'conditional_observed'
                info = result[key] = {'status': saved['status']}
                if score:
                    info.update(draws_per_side=score['draws_per_side'],guard_passed=score['passed'])
                    if equal:
                        info['C_matched'] = score['C']
                    else:
                        info.update(B=b,C=score['C'],J=b+score['C'])
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

