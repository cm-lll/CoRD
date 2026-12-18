"""Extract the pinned fitting inputs only. The archive can also be used in place."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = "CoRD-typedPGD-same-draws.zip"
SHA256 = "50e95bb195589d2429b85431cb9c6ebbfd3f85d596cced7ee96efcc9d56b1d4e"
ROOT = Path(__file__).resolve().parents[1]
PREFIX = "CoRD-typedPGD/"


def frozen():
    name = "frozen/archives/" + ARCHIVE
    if (ROOT / name).is_file():
        data = (ROOT / name).read_bytes()
    else:
        with ZipFile(ROOT / "review/CoRD-review-replay.zip") as archive:
            data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Unexpected classifier archive digest.")
    return ZipFile(BytesIO(data))


def main():
    from inputs import BANKS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="A new directory outside the repository")
    dest = parser.parse_args().work.resolve()
    if dest == ROOT or ROOT in dest.parents:
        parser.error("Use a fresh work directory outside the repository.")
    with frozen() as archive:
        dest.mkdir(parents=True, exist_ok=False)
        for folder in ("features", "inputs"):
            (dest / folder).mkdir()
            for bank in BANKS:
                name = folder + "/" + bank + ".npz"
                (dest / name).write_bytes(archive.read(PREFIX + name))
    print("Prepared 14 input files for seven datasets. No archived predictions extracted.")


if __name__ == "__main__":
    main()
