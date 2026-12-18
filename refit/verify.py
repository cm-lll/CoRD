"""Compare independently fitted predictions and scores to the immutable archive."""
import argparse
import csv
import gzip
from io import BytesIO, TextIOWrapper
from pathlib import Path
import numpy as np
from inputs import BANKS
from prepare import PREFIX, frozen


def score(ct, q, groups):
    """Compute the typed-PGD group, alignment and total scores for one report."""
    mask = ct.sum(axis=1) > 0
    if q.shape != mask.shape or not np.array_equal(np.isnan(q), ~mask):
        raise ValueError("Incorrect held-out prediction mask.")
    if not np.all((q[mask] >= 0) & (q[mask] <= 1)):
        raise ValueError("Invalid held-out probability.")
    z = np.nan_to_num(q)
    p, n = ct[:, 0, :].astype(float), ct[:, 1, :].astype(float)
    _, ids = np.unique(groups, return_inverse=True)
    w = (p + n).sum(0)
    mean = np.bincount(ids, weights=((p + n) * z).sum(0)) / np.bincount(ids, weights=w)

    def value(prob):
        lp = np.log2(np.clip(prob, 1e-10, 1))
        lq = np.log2(np.clip(1 - prob, 1e-10, 1))
        return 1 + (p * lp + n * lq).sum() / w.sum()

    total = np.clip(value(z), 0, 1)
    group = np.clip(value(mean[ids]), 0, total)
    return np.array([group, total - group, total])


def compare(archive, folder, path):
    fresh = folder / path
    if not fresh.is_file():
        raise SystemExit(f"Missing refit result {path}. Complete the fit or specify the tested subset.")
    with np.load(fresh, allow_pickle=False) as actual, np.load(
            BytesIO(archive.read(PREFIX + path)), allow_pickle=False) as old:
        if set(actual.files) != set(old.files):
            raise ValueError(f"Different prediction fields in {path}")
        delta = 0.
        result = {}
        for name in old.files:
            a, b = actual[name], old[name]
            if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
                raise ValueError(f"Different prediction shape or mask in {path}")
            used = ~np.isnan(b)
            if not np.all((a[used] >= 0) & (a[used] <= 1)):
                raise ValueError(f"Invalid probabilities in {path}")
            delta = max(delta, float(np.max(np.abs(a[used] - b[used]))))
            result[name] = a
    return result, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--banks", choices=BANKS, nargs="+", default=BANKS)
    parser.add_argument("--reports", type=int, nargs="+")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--atol", type=float, default=1e-4,
                        help="Max absolute difference allowed for any probability or score")
    args = parser.parse_args()
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error("Expected a finite, nonnegative absolute tolerance.")
    if args.reports and (args.audit or any(i < 0 or i >= 594 for i in args.reports)):
        parser.error("--reports takes indices 0..593 and cannot be combined with --audit.")
    reports = sorted(set(args.reports)) if args.reports else range(594)
    maxdiff = 0.
    with frozen() as archive:
        if not args.audit:
            data = archive.read(PREFIX + "expected/reports.csv.gz")
            rows = csv.DictReader(TextIOWrapper(BytesIO(gzip.decompress(data)), encoding="utf-8"))
            reference = {(r["bank"], int(r["i"])): [float(r["pgd" + k]) for k in "BCJ"] for r in rows}
            if len(reference) != 4158:
                raise ValueError("Incomplete score reference.")
        for bank in dict.fromkeys(args.banks):
            worst = np.zeros(4)
            if args.audit:
                checks = [f"small_{bank}_{i}" for i in (216, 217, 222, 225, 585)]
                checks.extend(f"native_{bank}{suffix}" for suffix in ("", "_1", "_2"))
                for name in checks:
                    _, delta = compare(archive, args.work, f"check/{name}.npz")
                    worst[0] = max(delta, worst[0])
                print(bank, "8 audit files, max probability difference", worst[0])
            else:
                with np.load(BytesIO(archive.read(PREFIX + f"inputs/{bank}.npz"))) as d:
                    ptr, counts, code, idx = (d[k] for k in ("ptr", "counts", "code", "idx"))
                out = args.work / f"verified-{bank}.csv"
                with out.open("w", newline="") as f:
                    table = csv.writer(f)
                    table.writerow(["index", "B", "C", "J", "max_probability_error", "abs_B", "abs_C", "abs_J"])
                    for i in reports:
                        saved, delta = compare(archive, args.work, f"probs/full_{bank}_{i:04d}.npz")
                        r = slice(*ptr[i:i+2])
                        scores = score(counts[:, :, r], saved["q"], code[idx[r]])
                        diff = np.abs(scores - reference[bank, i])
                        table.writerow([i, *scores, delta, *diff])
                        worst = np.maximum(worst, np.r_[delta, diff])
                print(bank, len(reports), "reports, max absolute differences (probability, B, C, J)", worst)
            if not np.isfinite(worst).all():
                raise SystemExit("Non-finite difference.")
            maxdiff = max(maxdiff, float(worst.max()))
    if maxdiff > args.atol:
        raise SystemExit(f"Maximum difference {maxdiff:g} exceeds absolute tolerance {args.atol:g}.")
    print("Within the stated numerical tolerance", args.atol)


if __name__ == "__main__":
    main()
