"""Verify the current CoRD estimator, Figures 1, 3, 4, A1 and A2 and Tables 1, 2, A1 and A2 offline."""
import argparse
import hashlib
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import os

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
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


def run_current(folder, appendix, source, full=False):
    """Compute current analyses in disposable storage. Leave the checkout untouched."""
    from analysis.tables import verify as verify_tables
    analysis = ROOT / "analysis"
    with tempfile.TemporaryDirectory(prefix="tables-",dir=folder) as tmp:
        work = Path(tmp)
        for label in ("frequency-replay", "typedPGD-same-draws"):
            with zipfile.ZipFile(folder / "frozen/archives" / ("CoRD-"+label+".zip")) as z:
                z.extractall(work)
        data = work / "CoRD-frequency-replay"
        inputs = work / "CoRD-typedPGD/inputs"
        scores = data / "expected/reports.csv.gz"

        def task(name,*args):
            print("Checking",name,flush=True)
            subprocess.run([sys.executable,"-B",str(analysis / (name+".py")),
                            *map(str,args)],cwd=work,check=True)

        task("boundary",scores)
        task("paired",ROOT)
        task("check_sensitivity",ROOT,"--out",work)
        task("check_medium",appendix,data/"src")
        task("check_proposals",appendix,scores,inputs)
        task("one_group",appendix,scores,inputs)
        task("extra",appendix,data/"src/model.py")
        task("check_mixture",appendix)
        task("joint_budgets", data)
        task("figure_a2")
        verify_tables(work,appendix,source,full=full)
        if source:
            print("All data rows agree with the supplied manuscript. Figures 3, 4 and A2 use Sensitivity.pdf, Ablation.pdf and SensitivityChecks.pdf.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also refit three kernel classifiers and recompute native scores, CoRD and typed-PGD from frozen inputs.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="A copy of the pinned review ZIP.")
    parser.add_argument("--check-tex", type=Path, help="Optional local manuscript to check against the four tables and Figures 3, 4 and A2.")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run replay with Python assertions enabled.")
    print("Checking historical inputs and archived diagnostics first.", flush=True)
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
        # The archived illustration is covered by the frozen manifest.
        # Verify the new movie graph independently of the historical example.
        run(ROOT, "check_figure1.py")
        subprocess.run([sys.executable, "-B", str(ROOT / "refit/check_tables.py"), "--archive-only"], check=True)
        for f in (folder / "refit").iterdir():
            if f.name not in ("README.md", "check_tables.py"):
                same(f, ROOT / "refit" / f.name)
        for f in (folder / "frozen" / "method").iterdir():
            if f.is_file() and f.name not in ("estimator.py", "requirements.txt"):
                same(f, ROOT / "cord" / f.name)
        for name in ("reference_stats.csv",):
            same(folder / name, ROOT / name)
        same(ROOT / "cord/requirements.txt", ROOT / "requirements.txt")
        for script in ("manuscript_tables.py", "verify_tables.py"):
            same(folder / script, ROOT / "review" / script)
        same(folder / "timing/SUMMARY.txt", ROOT / "review/timing.txt")
        print("Verified archive digest, manifest and unchanged frozen inputs. Old table numbers in archived logs are historical.", flush=True)
        run(folder, "sanity.py", capture=True)
        print("Historical input and boundary checks passed.", flush=True)
        tables = folder / "tables"
        rows = ("bydata.tex", "controls.tex", "ablation.tex", "extra.tex")
        for row in rows:
            same(tables / row, ROOT / "tables/historical" / row)
            (tables / row).rename(folder / ("expected-" + row))
        run(folder, "manuscript_tables.py", capture=True)
        for row in rows:
            same(tables / row, folder / ("expected-" + row))
        report = run(folder, "timing/check_csv.py", capture=True)
        if report.strip() != (folder / "timing/SUMMARY.txt").read_text().strip():
            raise SystemExit("Timing aggregates differ from the saved results.")
        print("Historical table inputs and timing summaries agree with the archive.", flush=True)
        appendix = folder / "appendix"
        with zipfile.ZipFile(APPENDIX) as archive:
            archive.extractall(appendix)
        for name in ("check.py", "sensitivity.py", "crosscheck.py"):
            same(appendix / name, ROOT / "appendix" / name)
        same(appendix / "expected/sensitivity.csv", ROOT / "appendix/sensitivity.csv")
        same(folder / "frozen/method/estimator.py", appendix / "methods/estimator.py")
        for name in ("access_sparse.cpp", "forms.py"):
            same(appendix / "methods" / name, ROOT / "cord" / name)
        same(appendix / "requirements.txt", folder / "frozen/method/requirements.txt")
        command = [sys.executable, "-B", "check.py", "--main-data", str(folder)]
        subprocess.run(command, cwd=appendix, check=True)
        run_current(folder, appendix, args.check_tex, args.full)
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
