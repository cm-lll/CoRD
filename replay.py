"""Verify CoRD Tables 1–4, B1–B2 and C1–C2 offline."""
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
SHA256 = "b0513cf7f0d0329098222e15b6af95a0c86ea2de045cb324f387f6b5614f0d9d"


APPENDIX = ROOT / "appendix/CoRD-appendix-evidence.zip"
APPENDIX_SHA256 = "85785a6c2fb875549d58202699a45ae00f1c1c6c92f8f3f970ee2da43c67bfb9"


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
    source = path.read_text(encoding="utf-8").split(r"\begin{appendices}", 1)[0]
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
    parser.add_argument("--check-tex", type=Path, help="Optional local manuscript to check against all eight tables.")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run replay with Python assertions enabled.")
    verify(args.archive, SHA256)
    verify(APPENDIX, APPENDIX_SHA256)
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
        appendix = folder / "appendix"
        with zipfile.ZipFile(APPENDIX) as archive:
            archive.extractall(appendix)
        for name in ("check.py", "sensitivity.py", "crosscheck.py", "README.md"):
            same(appendix / name, ROOT / "appendix" / name)
        same(appendix / "expected/sensitivity.csv", ROOT / "appendix/sensitivity.csv")
        for name in ("access_sparse.cpp", "estimator.py", "forms.py"):
            same(appendix / "methods" / name, ROOT / "cord" / name)
        same(appendix / "requirements.txt", ROOT / "requirements.txt")
        command = [sys.executable, "-B", "check.py", "--main-data", str(folder)]
        if args.check_tex:
            command.extend(["--tex", str(args.check_tex.resolve())])
        subprocess.run(command, cwd=appendix, check=True)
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
