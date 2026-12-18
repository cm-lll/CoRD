"""Verify the CoRD four-table archive and rebuild the reported numbers offline."""
import argparse
import hashlib
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from frequency import replay as replay_frequency

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "review" / "CoRD-review-replay.zip"
SHA256 = "70fb66057e3615e2dd759046ae3aba605befc7a263b9299a72d1006ace998530"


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


def check_manuscript(path, tables, rows):
    source = path.read_text(encoding="utf-8")
    blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", source, re.S)
    if len(blocks) != len(rows):
        raise SystemExit("Expected four numbered tables.")
    for block, row, label in zip(blocks, rows, ("main", "controls", "ablation", "extra")):
        if r"\label{tab:" + label + "}" not in block:
            raise SystemExit("Unexpected table label or order: " + label)
        body = block[block.index(r"\midrule"):block.index(r"\bottomrule")]
        if body.strip() != (tables / row).read_text(encoding="utf-8").strip():
            raise SystemExit("Manuscript rows differ from " + row)
    print("Four manuscript table bodies verified, including boldface and rounding.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also recompute scores from counts and predictions.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="A copy of the pinned review ZIP.")
    parser.add_argument("--check-tex", type=Path, help="Optional local manuscript to check against the four rebuilt tables.")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run replay with Python assertions enabled.")
    verify(args.archive, SHA256)
    with tempfile.TemporaryDirectory(prefix="cord-") as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(folder)
        for line in (folder / "MANIFEST.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            verify(folder / name, digest)
        same(folder / "frequency.py", ROOT / "frequency.py")
        same(folder / "figure1.py", ROOT / "figure1.py")
        for f in (folder / "refit").iterdir():
            same(f, ROOT / "refit" / f.name)
        for f in (folder / "frozen" / "method").iterdir():
            if f.is_file():
                same(f, ROOT / "cord" / f.name)
        for name in ("PROTOCOL.md", "reference_stats.csv"):
            same(folder / name, ROOT / name)
        same(folder / "frozen/method/requirements.txt", ROOT / "requirements.txt")
        for script in ("manuscript_tables.py", "verify_tables.py"):
            same(folder / script, ROOT / "review" / script)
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
        if args.check_tex:
            check_manuscript(args.check_tex, tables, rows)
        report = run(folder, "timing/check_csv.py", capture=True)
        if report.strip() != (folder / "timing/SUMMARY.txt").read_text().strip():
            raise SystemExit("Timing aggregates differ from the saved results.")
        print("Tables 1–4 and the timing summaries for Section 4.6 agree with the archive.", flush=True)
        if args.full:
            for archive_name, directory in (
                ("CoRD-frequency-replay.zip", "CoRD-frequency-replay"),
                ("CoRD-typedPGD-same-draws.zip", "CoRD-typedPGD"),
            ):
                with zipfile.ZipFile(folder / "frozen/archives" / archive_name) as archive:
                    archive.extractall(folder / "deep")
                if directory == "CoRD-frequency-replay":
                    replay_frequency(folder / "deep" / directory)
                else:
                    run(folder / "deep" / directory, "replay.py")
            print("Verified scores from both saved counts and held-out predictions.", flush=True)


if __name__ == "__main__":
    main()
