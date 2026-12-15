"""Revisit the controlled diagnostic using only counts and held-out predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from core.repeated import count_inputs, predict

ROOT = Path(__file__).resolve().parent


def score(p):
    # Test positions 0:48 are real, 48:96 are generated.
    assert p.shape[-1] == 96 and np.all((0 <= p) & (p <= 1))
    prob = np.concatenate([p[..., :48], 1-p[..., 48:]], axis=-1)
    return np.clip(1 + np.log2(prob + 1e-10).mean(axis=-1), 0, 1)


def replay():
    df = pd.read_csv(ROOT / "batches.csv")
    assert len(df) == 248 and df.key.is_unique
    with np.load(ROOT / "probabilities.npz", allow_pickle=False) as f:
        first, repeated = score(f['single']), score(f['sigmoid'])
        np.testing.assert_allclose(first, df[['one_struct', 'one_pgd']], atol=2e-7, rtol=0)
        np.testing.assert_allclose(repeated, df[['repeat_struct', 'repeat_pgd']], atol=2e-7, rtol=0)
        hits, features, expected = f['hits'], f['component'], f['sigmoid']
        assert hits.shape == (248, 2, 192) and features.shape == (248, 4, 2, 96)
        assert hits.min() >= 0 and hits.max() <= 128
        for i, trial in enumerate(hits):
            x = count_inputs(trial)
            for j in (0, 1):
                p, _ = predict(x, *features[i, j*2:j*2+2])
                np.testing.assert_allclose(p, expected[i, j], atol=2e-7, rtol=0)
    # Use original full precision scores for rounding after float32 trace checks.
    strong = df[(df.kind == "cross") & df.truth.between(.14, .16)].copy()
    assert len(strong) == 60 and strong.bank.nunique() == 6
    rows = []
    for name in ("pgd", "struct"):
        x = strong[["bank", "one_"+name, "repeat_"+name]].copy()
        x.columns = ["bank", "single", "repeated"]
        x["mae"] = (x.repeated - strong.truth).abs()
        rows.append(dict(method=name, **x.groupby("bank").mean().mean().to_dict()))
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "controlled.csv", index=False)
    print(result.round(5).to_string(index=False))
    print("PASS: 248 controlled batches and 60 cross-relation batches near 0.15 bit.")


if __name__ == "__main__":
    replay()

