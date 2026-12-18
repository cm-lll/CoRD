"""Compare two typed simple graphs with the estimator from the four-table manuscript."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent / "cord"
sys.path.insert(0, str(SOURCE))
from estimator import estimate
import figure1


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


def sample(exe, graph, seed, side):
    counts = Counter()
    for part in range(3):
        key = f"cord-v2/{seed}/{side}/{part}".encode("ascii")
        token = int(hashlib.sha256(key).hexdigest()[:16], 16)
        lines = subprocess.check_output([exe, "simple", graph, str(token), "8192"], text=True).splitlines()
        trailer = lines.pop().split()
        if len(trailer) != 5 or trailer[0] != "END" or int(trailer[2]) != 8192:
            raise RuntimeError("Too few eligible five-node sets within the proposal budget.")
        for line in lines:
            *pattern, count = map(int, line.split())
            counts[tuple(pattern)] += count
    if sum(counts.values()) != 24576:
        raise RuntimeError("Sample count mismatch.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", type=Path, help="Reference then generated graph")
    parser.add_argument("--demo", action="store_true", help="Run the Figure 1 example and sample both synthetic graphs.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-counts", type=Path, help="A new folder for two reusable JSON histograms.")
    args = parser.parse_args()
    if len(args.graphs) != (0 if args.demo else 2):
        parser.error("Use --demo or supply two graph files.")
    if not shutil.which("g++"):
        parser.error("Install g++ with C++17 support.")
    with tempfile.TemporaryDirectory(prefix="cord-sample-") as tmp:
        work = Path(tmp)
        graphs = args.graphs
        if args.demo:
            graphs = [work / "real.txt", work / "generated.txt"]
            for side, graph in enumerate(graphs):
                figure1.write_graph(graph, side)
        for graph in graphs:
            validate(graph)
        exe = work / "sample"
        subprocess.run(["g++", "-std=c++17", "-O3", SOURCE / "access_sparse.cpp", "-o", exe], check=True)
        a, b = [sample(exe, g, args.seed, i) for i, g in enumerate(graphs)]
    if args.save_counts:
        args.save_counts.mkdir(parents=True, exist_ok=False)
        for filename, hist in [("reference.json", a), ("generated.json", b)]:
            data = {",".join(map(str, k)): v for k, v in hist.items()}
            (args.save_counts / filename).write_text(json.dumps(data, sort_keys=True))
    v = estimate(a, b)
    result = dict(B=v["B"]["new"], C=v["obs"]["new"], J=v["J"],
                  matched=None if v["matched"] is None else v["matched"]["new"],
                  overlap=v["overlap"], N=sum(a.values()))
    if args.demo:
        if any(set(obs) != set(figure1.exact(i)) for i, obs in enumerate((a, b))):
            raise RuntimeError("The sampled patterns differ from the Figure 1 graph types.")
        result["figure1_exact"] = figure1.example()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
