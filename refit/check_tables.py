"""Compare refitted typed-PGD errors against all its printed cells in Tables 1 and 2."""
import argparse
import csv
import gzip
import io
import re
from pathlib import Path
from statistics import mean

from prepare import PREFIX, ROOT, frozen

BANKS = ["ACM", "DBLP", "Hetionet", "IMDB", "LastFM", "MovieLens", "PubMed"]


def cells(rows, metric):
    ref = mean(abs(float(r["pgd" + metric]) - float(r[metric])) for r, _ in rows)
    fit = mean(abs(float(v[metric]) - float(r[metric])) for r, v in rows)
    return ref, fit


def printed(name):
    out = []
    for line in (ROOT / "tables" / name).read_text().splitlines():
        if " & " in line:
            field = line.split(" & ")[2]
            out.append(float(re.sub(r"\\textbf\{(.*)\}", r"\1", field)))
    return out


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
        for bank in BANKS + ["Mean"]:
            rows = [(r, v) for r, v in natural if bank == "Mean" or r["bank"] == bank]
            results.append(("1", bank, k, *cells(rows, k)))
    for control in ("same", "groups", "align", "weak"):
        rows = [(r, v) for r, v in pairs if r["control"] == control]
        for k in ("C" if control == "groups" else "CJ"):
            results.append(("2", control, k, *cells(rows, k)))
    text = printed("bydata.tex") + printed("controls.tex")
    if len(text) != len(results) or len(results) != 23:
        raise ValueError("Expected 16 typed-PGD entries in Table 1 and 7 in Table 2.")
    differences = 0
    with (work / "typed-pgd-cells.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["table", "subset", "metric", "archived_mae", "refitted_mae", "delta", "same_at_7_decimals"])
        for (number, label, k, archived, refitted), target in zip(results, text):
            if f"{archived:.7f}" != f"{target:.7f}":
                raise ValueError(f"Archived MAE disagrees with the published cell {number} {label} {k}.")
            same = f"{refitted:.7f}" == f"{target:.7f}"
            table.writerow([number, label, k, archived, refitted, refitted - archived, same])
            if not same:
                differences += 1
                print("Changed", number, label, k, f"{archived:.7f}", f"{refitted:.7f}")
    print("Agreement at seven decimal places", len(results) - differences, "of", len(results))
    print("Maximum absolute MAE difference (bits)", max(abs(r[4] - r[3]) for r in results))
    if differences:
        raise SystemExit("Some refitted values differ at the displayed precision.")


if __name__ == "__main__":
    main()
