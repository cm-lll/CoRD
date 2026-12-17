"""Compare two typed simple graphs with the estimator of the five-table paper."""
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


def movies(graph, same):
    """Eight separate five-node components. Only film alignment varies."""
    edges = []
    for i in range(8):
        offset = 5 * i
        film = 3 + i % 2
        actor_film = film if i < same else 7 - film
        for u, v, relation in [(0, film, 1), (1, actor_film, 2), (2, 3, 3), (2, 4, 3)]:
            edges.append(f"{offset + u} {offset + v} {relation}")
    graph.write_text("40 32\n" + " ".join(["0 1 2 3 3"] * 8) + "\n" + "\n".join(edges) + "\n")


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
    parser.add_argument("--demo", action="store_true", help="Use the illustrative film graphs.")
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
            movies(graphs[0], 6)
            movies(graphs[1], 2)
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
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
