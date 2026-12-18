# CoRD

**Measuring cross-relation discrepancy in generated heterogeneous graphs** · [v2.1.0](https://github.com/cm-lll/CoRD/tree/v2.1.0) · four-table manuscript

CoRD compares one reference graph with one generated graph. It samples connected, induced five-node subgraphs with at least two edge types. It groups subgraphs by the shape of each relation layer, then measures how often the layers share nodes in different ways within each group.

- **B** measures the difference in group frequencies.
- **C** measures the contribution of alignment within groups.
- **J = B + C** estimates Jensen–Shannon divergence in bits for the local subgraph distributions. A zero score does not establish graph isomorphism.
- **matched** compares alignments after matching group frequencies. It is a separate diagnostic. **overlap** reports the common group mass.

## Reproduce Tables 1–4

Use Python 3.9 in a clean environment. Run the following from the repository root. After installation both checks run offline on a CPU.

```sh
python -m pip install -r requirements.txt
python -B replay.py
python -B replay.py --full
```

The first replay checks the archive, the frozen estimator and boundary cases. It aligns 4,158 reports, reconstructs the numerical rows for Tables 1–4 and checks Section 4.6 against saved timing observations. The full replay also computes scores from saved counts and held-out classifier probabilities. Both use temporary directories and leave the archive unchanged.

| Paper results | Checked files |
| --- | --- |
| Table 1 · Natural generator outputs | [Dataset rows](tables/bydata.tex), [generator breakdown](tables/generator.csv) |
| Table 2 · Controlled changes | [Controls](tables/controls.tex) |
| Table 3 · Contributions of the two corrections | [Ablation](tables/ablation.tex) |
| Table 4 · Additional generator settings | [Additional outputs](tables/extra.tex) |
| Section 4.6 · Sampling and scoring time | [Timing summary](review/timing.txt) |

The four tables contain 80, 35, 16 and 30 numeric results, respectively. The [table renderer](review/manuscript_tables.py) and [aggregation script](review/verify_tables.py) are mirrored from the ZIP. Use the extracted ZIP to run them directly. The [sample-size curve](tables/budget.csv) corresponds to Figure 3. Joint correction is retained in the underlying files and in Table 4.

If you have the current manuscript source, you can also verify its four table bodies locally. The manuscript is not distributed here.

~~~sh
python -B replay.py --check-tex path/to/sn-article.tex
~~~

[Experimental protocol](PROTOCOL.md) · [Standalone ZIP](https://raw.githubusercontent.com/cm-lll/CoRD/v2.1.0/review/CoRD-review-replay.zip) · [Instructions inside the ZIP](review/INSTRUCTIONS.md) · [Checksums](SHA256SUMS)

The ZIP contains the data and scripts for numerical replay. To inspect regenerated tables on disk, extract it and follow the instructions inside. Its SHA-256 is `7b5de1627d370515bd7d32a6a49c72c235e49ab02fe0115f742dc6072b9fbedb`.

## Compare two graphs

On Linux with g++ and C++17, run the example below. It samples 24,576 subgraphs per graph. The director and actor share a film in six of eight components in one graph and two of eight in the other. Each layer has the same shape. The exact local divergence is approximately 0.18872 bits. Sampling introduces small fluctuations.

```sh
python -B compare.py --demo --save-counts demo-counts
python -B cord/score.py demo-counts/reference.json demo-counts/generated.json
```

For new graphs use `python -B compare.py reference.txt generated.txt --seed 0`. Each file contains the node count and edge count on the first line, one integer type for every node on the second line and one edge per remaining line (`u v relation`). Node indices start at zero. Use consistent node types (0–15) and relation codes (1–30) across graphs. The sampler accepts simple undirected graphs without loops. If it cannot draw enough eligible sets within its proposal limit, it stops without a score. The optional `--save-counts` path must be a new directory.

With saved histograms, only Python is required. Each JSON object maps a comma-separated canonical key to a positive integer multiplicity. The key contains five sorted node types followed by the ten upper-triangular edge codes in row order (zero denotes an absent edge). Use the lexicographically smallest encoding over type-preserving permutations. Both histograms must have the same positive total. See [the estimator](cord/estimator.py) and [group definitions](cord/forms.py).

## Reproduction scope and versions

The archive includes derived counts, saved estimates, held-out predictions and timing records. Replay does not retrain generators or classifiers, rebuild the exact graph census or benchmark new hardware. Raw graphs and third-party model weights are excluded. Obtain them separately under the providers' terms for independent training. The classifier archive contains a separate refitting guide. The demo uses only synthetic data.

The [previous release](https://github.com/cm-lll/CoRD/tree/v2.0.0) uses the same two input archives and estimator with an earlier table layout. The [eight-table version](https://github.com/cm-lll/CoRD/tree/v1.2.0) is preserved in [legacy/v1.2.0](legacy/v1.2.0). Its estimator and protocol differ. Use the top-level commands above for the current manuscript.
