"""Recompute the frozen frequency experiment and audit floating-point boundary cases."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


def verify(folder, manifest):
    for line in (folder / manifest).read_text().splitlines():
        checksum, name = line.split("  ", 1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("Unexpected file digest for " + name)


def compare(expected, actual):
    pd.testing.assert_frame_equal(expected, actual, rtol=1e-9, atol=1e-11, check_exact=False)


def check_null(folder, expected, actual):
    # Exact equality to zero is discontinuous. Check both reported counts against
    # their own rows before allowing any rounding difference in the indicator.
    compare(expected.drop(columns="zero"), actual.drop(columns="zero"))
    changed = np.flatnonzero(expected.zero.to_numpy() != actual.zero.to_numpy())
    if not len(changed):
        return
    tables = [pd.read_csv(folder / subdir / "reports.csv.gz") for subdir in ("expected", "outputs")]
    compare(*tables)
    eps = 16 * np.finfo(float).eps
    for i in changed:
        r = expected.iloc[i]
        values = []
        for table, summary in zip(tables, (expected, actual)):
            panel = table.family.replace(dict.fromkeys(["cp", "rescal", "bcm", "vae", "same"], "main"))
            mask = ((table.series == r.series) & (panel == r.panel) &
                    (table.n == r.n) & (table.control == r.control))
            key = r.target + "_" + r.method
            if r.target == "B" and r.method != "new":
                key = "B_raw"
            v = table.loc[mask, key].to_numpy()
            if np.count_nonzero(v == 0) != summary.zero.iloc[i] or np.isfinite(v).sum() != r.valid:
                raise ValueError(f"Invalid zero or finite count for null row {i}")
            values.append(v)
        a, b = values
        flipped = (a == 0) != (b == 0)
        largest = np.max(np.abs(np.r_[a[flipped], b[flipped]]))
        if not np.isfinite(largest) or largest > eps:
            raise ValueError(f"Zero-count mismatch above roundoff for null row {i}")
        print(f"Zero diagnostic for {r.panel} {r.control} n={r.n} {key}: "
              f"archived {r.zero}, recomputed {actual.zero.iloc[i]}, largest changed value {largest:.6g}")


def replay(folder, development=False):
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    verify(folder, "SHA256SUMS")
    verify(folder, "checks/frozen.sha256")
    for sub in ("outputs", "logs"):
        (folder / sub).mkdir(exist_ok=True)
    steps = ["diagnose", "evaluate", "summarize", "flat_check", "numerics"]
    if development:
        steps += ["develop", "test_dev2", "test_dev3"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for step in steps:
        print("Recomputing", step, flush=True)
        with (folder / "logs" / (step + ".log")).open("w") as log:
            subprocess.run([sys.executable, "-B", "src/" + step + ".py"],
                           cwd=folder, check=True, env=env, stdout=log)
    for f in sorted((folder / "expected").glob("*.csv*")):
        if not development and f.name in {"development.csv", "comparison.csv", "recheck.csv"}:
            continue
        a, b = pd.read_csv(f), pd.read_csv(folder / "outputs" / f.name)
        if f.name == "null.csv":
            check_null(folder, a, b)
        else:
            compare(a, b)
        print(f.name, len(a), "rows OK")
    print("CoRD finite-sample audit complete.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Extracted CoRD-frequency-replay directory")
    p.add_argument("--full", action="store_true", help="Also replay the historical development steps.")
    args = p.parse_args()
    replay(args.folder.resolve(), args.full)
