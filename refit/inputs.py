"""Access only fold counts, row indices and feature vectors for fitting."""
import numpy as np

BANKS = ("ACM", "DBLP", "Hetionet", "IMDB", "LastFM", "MovieLens", "PubMed")


def counts_for(folder, bank):
    with np.load(folder / "inputs" / (bank + ".npz")) as a:
        d = {key: a[key] for key in ("ptr", "idx", "counts")}
    assert len(d["ptr"]) == 595 and d["counts"].shape == (3, 2, len(d["idx"]))
    return d


def samples(d, x, i):
    area = slice(*d["ptr"][i:i+2])
    counts = d["counts"][:, :, area]
    assert np.all(counts.sum(axis=2) == 8192)
    return x[d["idx"][area]], counts
