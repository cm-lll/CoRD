"""Compare refitted typed-PGD errors against all its printed cells in Tables 1 and 2."""
import argparse
import csv
import gzip
import io
import re
import json
from pathlib import Path
from statistics import mean

from prepare import PREFIX, ROOT, frozen

BANKS = ["ACM", "DBLP", "Hetionet", "IMDB", "LastFM", "MovieLens", "PubMed"]


def cells(rows, metric):
    ref = mean(abs(float(r["pgd" + metric]) - float(r[metric])) for r, _ in rows)
    fit = mean(abs(float(v[metric]) - float(r[metric])) for r, v in rows)
    return ref, fit


def printed(label):
    data = json.loads((ROOT / "tables/current.json").read_text(encoding="utf-8"))
    return [float(re.sub(r"\\textbf\{(.*)\}", r"\1", row[2 if label == "controls" else 1])) for row in data[label]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Folder with all seven verified CSV files from verify.py")
    work = parser.parse_args().work
    with frozen() as a:
        data = gzip.decompress(a.read(PREFIX + "expected/reports.csv.gz")).decode("utf-8")
    reference = {(r["bank"], int(r["i"])): r for r in csv.DictReader(io.StringIO(data))}
    if len(reference) != 4158:
        raise ValueError("Incomplete reference scores.")
    pairs = []
    used = set()
    for bank in BANKS:
        with (work / f"verified-{bank}.csv").open() as f:
            for row in csv.DictReader(f):
                key = (bank, int(row["index"]))
                if key in used or key not in reference:
                    raise ValueError("Invalid bank or duplicate report.")
                used.add(key)
                for metric in "BCJ":
                    if not 0 <= float(row[metric]) <= 1:
                        raise ValueError("Invalid score.")
                if abs(float(row["B"]) + float(row["C"]) - float(row["J"])) > 1e-12:
                    raise ValueError("Inconsistent score decomposition.")
                pairs.append((reference[key], row))
    if used != reference.keys():
        raise ValueError("Run full verification for all seven datasets before comparing the tables.")
    natural = [(r, v) for r, v in pairs if r["control"] == "real"]
    results = []
    for k in "CJ":
        subset = [(r, v) for r, v in natural if int(r["block"]) >= 5]
        if len(subset) != 336:
            raise ValueError("Incomplete subset for references 5 and 6.")
        results.append(("1", "Refs. 5-6", k, *cells(subset, k)))
        for bank in BANKS + ["Mean"]:
            rows = [(r, v) for r, v in natural if bank == "Mean" or r["bank"] == bank]
            results.append(("1", bank, k, *cells(rows, k)))
    for control in ("same", "groups", "align", "weak"):
        rows = [(r, v) for r, v in pairs if r["control"] == control]
        for k in ("C" if control == "groups" else "CJ"):
            results.append(("2", control, k, *cells(rows, k)))
    text = printed("main") + printed("controls")
    if len(text) != len(results) or len(results) != 25:
        raise ValueError("Expected 18 typed-PGD entries in Table 1 and 7 in Table 2.")
    differences = 0
    with (work / "typed-pgd-cells.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["table", "subset", "metric", "archived_mae", "refitted_mae", "delta", "same_at_printed_precision"])
        for (number, label, k, archived, refitted), target in zip(results, text):
            if round(archived * 1e6, 1) != target:
                raise ValueError(f"Archived MAE disagrees with the published cell {number} {label} {k}.")
            same = round(refitted * 1e6, 1) == target
            table.writerow([number, label, k, archived, refitted, refitted - archived, same])
            if not same:
                differences += 1
                print("Changed", number, label, k, f"{archived:.7f}", f"{refitted:.7f}")
    print("Agreement at 0.1 millionths of a bit", len(results) - differences, "of", len(results))
    print("Maximum absolute MAE difference (bits)", max(abs(r[4] - r[3]) for r in results))
    if differences:
        raise SystemExit("Some refitted values differ at the displayed precision.")


if __name__ == "__main__":
    main()
