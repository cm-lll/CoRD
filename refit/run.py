"""Refit the typed-PGD classifier on the archived descriptors, one GPU per process."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

for key in ("TABPFN_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"

# Keep the original fit's numerical library loading order. On Linux, loading
# torch first can change low-order bits in predictions on identical inputs.
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from tabpfn import TabPFNClassifier
from tabpfn.classifier import ModelVersion
import weights
from inputs import BANKS, counts_for, samples

CHECKPOINT = "5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12"


def classifier(path):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT:
        raise SystemExit("Supply the licensed TabPFN v2.5 default classifier checkpoint with the documented SHA-256.")
    if not torch.cuda.is_available():
        raise SystemExit("Install CUDA-enabled PyTorch 2.5.1 and select an available GPU.")
    torch.set_num_threads(1)
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_5, device="cuda", n_estimators=4, model_path=str(path.resolve()),
        inference_precision=torch.float32, random_state=0, softmax_temperature=0.9)
    return model


def predict(model, x, counts, bank, i, fold, mode="full", check=False):
    # Fit all preprocessing and the classifier without this fold.
    t = counts.sum(axis=0) - counts[fold]
    vi = np.flatnonzero(counts[fold].sum(axis=0))
    assert np.all(t.sum(axis=1) == 16384)
    tr = np.concatenate([np.repeat(np.arange(len(x)), row) for row in t])
    y = np.repeat([1, 0], 16384)
    if mode.startswith("small"):
        rng = np.random.default_rng(572911 + i + 9977 * fold)
        tr = np.concatenate([rng.choice(z, 512, False) for z in tr.reshape(2, -1)])
        y = np.repeat([1, 0], 512)
    cols = np.flatnonzero(np.ptp(x[np.unique(tr)], axis=0))
    pred = np.full(len(x), np.nan)
    if len(cols) == 0:
        pred[vi] = .5
        return pred
    xr = x[:, cols]
    xs = StandardScaler().fit(xr[tr]).transform(xr)
    native = mode in ("smallnative", "native")
    model.set_params(inference_config=None if native else {"FINGERPRINT_FEATURE": False})
    if native or mode == "smalldense":
        weights.reset()
    elif bank == "PubMed" and mode == "full":
        # The original high-memory jobs also collapsed exactly equal descriptor rows.
        a = np.ascontiguousarray(xs)
        key = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()
        ids = np.unique(key, return_inverse=True)[1]
        weights.use(ids[tr] * 2 + y, check)
    else:
        weights.use(tr * 2 + y, check)
    model.fit(xs[tr], y)
    pred[vi] = model.predict_proba(xs[vi])[:, 1].astype(float)
    assert np.isfinite(pred[vi]).all() and np.all((pred[vi] >= 0) & (pred[vi] <= 1))
    return pred


def save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def run(args):
    if not __debug__:
        raise SystemExit("Enable Python assertions for this run.")
    if not 0 <= args.shard < args.shards:
        raise SystemExit("Use 0 <= shard < shards.")
    model = classifier(args.checkpoint)
    t0 = time.monotonic()
    total = 0
    for name in ("probs", "check"):
        (args.work / name).mkdir(exist_ok=True)
    for j, bank in enumerate(args.banks):
        d = counts_for(args.work, bank)
        x = np.load(args.work / "features" / (bank + ".npz"))["x"]
        if args.audit:
            if j % args.shards != args.shard:
                continue
            folder = args.work / "check"
            for i in (216, 217, 222, 225, 585):
                rows, counts = samples(d, x, i)
                q = {k: predict(model, rows, counts, bank, i, 0, "small" + k, True)
                     for k in ("native", "dense", "compressed")}
                save(folder / f"small_{bank}_{i}.npz", **q)
            rows, counts = samples(d, x, 216)
            for fold, suffix in enumerate(("", "_1", "_2")):
                q = predict(model, rows, counts, bank, 216, fold, "native")
                save(folder / f"native_{bank}{suffix}.npz", native=q)
                torch.cuda.empty_cache()
            print(bank, "audit complete", flush=True)
            continue
        for i in (args.reports if args.reports is not None else range(594)):
            if (594 * j + i) % args.shards != args.shard:
                continue
            path = args.work / "probs" / f"full_{bank}_{i:04d}.npz"
            if args.resume and path.exists():
                continue
            rows, counts = samples(d, x, i)
            q = np.stack([predict(model, rows, counts, bank, i, f, check=total == 0) for f in range(3)])
            save(path, q=q)
            total += 1
            if total == 1 or total % 10 == 0 or args.reports is not None:
                print(bank, i, total, "reports", round(time.monotonic() - t0, 2), "s", flush=True)
            if bank == "PubMed":
                torch.cuda.empty_cache()
    weights.reset()
    print("Done", total, "reports", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--banks", choices=BANKS, nargs="+", default=BANKS)
    parser.add_argument("--reports", type=int, nargs="+")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Skip existing predictions from this run.")
    parser.add_argument("--audit", action="store_true", help="Run both sensitivity checks separately.")
    args = parser.parse_args()
    if args.reports and (args.audit or any(i < 0 or i >= 594 for i in args.reports)):
        parser.error("--reports takes indices 0..593 and cannot be combined with --audit.")
    run(args)
