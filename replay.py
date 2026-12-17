"""Verify the CoRD five-table archive and rebuild the reported numbers offline."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "review" / "CoRD-review-replay.zip"
SHA256 = "8a13cfbb8c77a8be74080c1956ed881e32627b90fb1c263d5c28070e132861af"


def verify(path, expected):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise SystemExit(f"Checksum mismatch in {path.name}")


def run(folder, script, capture=False):
    print(f"Running {script} ...", flush=True)
    return subprocess.run([sys.executable, "-B", script], cwd=folder,
                          check=True, text=True, stdout=subprocess.PIPE if capture else None).stdout


def same(a, b):
    if a.read_bytes() != b.read_bytes():
        raise SystemExit(f"Unexpected difference in {a.name} and {b.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also recompute scores from counts and predictions.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="A copy of the pinned review ZIP.")
    args = parser.parse_args()
    verify(args.archive, SHA256)
    with tempfile.TemporaryDirectory(prefix="cord-") as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(folder)
        for line in (folder / "MANIFEST.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            verify(folder / name, digest)
        for f in (folder / "frozen" / "method").iterdir():
            if f.is_file():
                same(f, ROOT / "cord" / f.name)
        for name in ("PROTOCOL.md", "reference_stats.csv"):
            same(folder / name, ROOT / name)
        same(folder / "frozen/method/requirements.txt", ROOT / "requirements.txt")
        same(folder / "README.md", ROOT / "review/INSTRUCTIONS.md")
        same(folder / "timing/SUMMARY.txt", ROOT / "review/timing.txt")
        print("Archive, manifest and estimator verified.", flush=True)
        run(folder, "sanity.py")
        tables = folder / "tables"
        rows = ("bydata.tex", "controls.tex", "ablation.tex", "extra.tex")
        for row in rows:
            same(tables / row, ROOT / "tables" / row)
            (tables / row).rename(folder / ("expected-" + row))
        run(folder, "manuscript_tables.py")
        for row in rows:
            same(tables / row, folder / ("expected-" + row))
        report = run(folder, "timing/check_csv.py", capture=True)
        if report.strip() != (folder / "timing/SUMMARY.txt").read_text().strip():
            raise SystemExit("Timing aggregates differ from the saved results.")
        print("Tables 1–4 and the timing summaries for Table 5 agree with the archive.", flush=True)
        if args.full:
            for archive_name, directory in (
                ("CoRD-frequency-replay.zip", "CoRD-frequency-replay"),
                ("CoRD-typedPGD-same-draws.zip", "CoRD-typedPGD"),
            ):
                with zipfile.ZipFile(folder / "frozen/archives" / archive_name) as archive:
                    archive.extractall(folder / "deep")
                run(folder / "deep" / directory, "replay.py")
            print("Verified scores from both saved counts and held-out predictions.", flush=True)


if __name__ == "__main__":
    main()
