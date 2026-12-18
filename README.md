# CoRD

**Measuring cross-relation discrepancy in generated heterogeneous graphs** · [v2.1.2](https://github.com/cm-lll/CoRD/tree/v2.1.2) · four-table manuscript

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

The first replay checks the archive, the frozen estimator and boundary cases. It aligns 4,158 reports, reconstructs the numerical rows for Tables 1–4 and checks Section 4.6 against saved timing observations. The full replay also computes scores from saved counts and held-out classifier probabilities. Both use temporary directories and leave the archive unchanged. A floating-point difference at zero in an auxiliary diagnostic is reported and checked against both sets of per-report values, as described in [the guide](review/INSTRUCTIONS.md).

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

[Experimental protocol](PROTOCOL.md) · [Standalone ZIP](https://raw.githubusercontent.com/cm-lll/CoRD/v2.1.2/review/CoRD-review-replay.zip) · [Instructions inside the ZIP](review/INSTRUCTIONS.md) · [Checksums](SHA256SUMS)

The ZIP contains the data and scripts for numerical replay. To inspect regenerated tables on disk, extract it and follow the instructions inside. Its SHA-256 is `b0513cf7f0d0329098222e15b6af95a0c86ea2de045cb324f387f6b5614f0d9d`.

## Compare two graphs

The [Figure 1 example](figure1.py) uses 1,000 disjoint five-node components per graph. The two highlighted patterns have the same individual relation layers. Only the first pattern has a shared endpoint for the two highlighted edges.

| Exact counts in Figure 1 | Reference | Generated |
| --- | ---: | ---: |
| All eligible subgraphs | 1,000 | 1,000 |
| Both highlighted patterns | 100 | 300 |
| Shared endpoint | 75 | 75 |
| Shared among highlighted | 75% | 25% |
| Shared among all subgraphs | 7.5% | 7.5% |

The script splits the remaining mass equally between the two other drawings. Its `figure1_exact` field reports the illustrative counts. The score fields use 24,576 random draws with replacement per graph. They may vary with the seed. The second command recomputes those scores from the saved histograms. Use Linux with g++ and C++17.

```sh
python -B compare.py --demo --save-counts demo-counts
python -B cord/score.py demo-counts/reference.json demo-counts/generated.json
```

For new graphs use `python -B compare.py reference.txt generated.txt --seed 0`. Each file contains the node count and edge count on the first line, one integer type for every node on the second line and one edge per remaining line (`u v relation`). Node indices start at zero. Use consistent node types (0–15) and relation codes (1–30) across graphs. The sampler accepts simple undirected graphs without loops. If it cannot draw enough eligible sets within its proposal limit, it stops without a score. The optional `--save-counts` path must be a new directory.

With saved histograms, only Python is required. Each JSON object maps a comma-separated canonical key to a positive integer multiplicity. The key contains five sorted node types followed by the ten upper-triangular edge codes in row order (zero denotes an absent edge). Use the lexicographically smallest encoding over type-preserving permutations. Both histograms must have the same positive total. See [the estimator](cord/estimator.py) and [group definitions](cord/forms.py).

## Refit typed-PGD

[Independent refit instructions](refit/README.md) include a separate dependency list, the expected checkpoint digest and checks for both individual predictions and table-level results. Run the CPU replay above to reproduce the archived results without a GPU.

## Reproduction scope and versions

The archive includes derived counts, saved estimates, held-out predictions and timing records. Replay does not retrain generators or classifiers, rebuild the exact graph census or benchmark new hardware. Raw graphs and third-party model weights are excluded. Obtain them separately under the providers' terms for independent training. The [standalone typed-PGD workflow](refit/README.md) can refit the classifier directly from the archived descriptors and fold counts using a separate CUDA environment and the licensed TabPFN checkpoint. The fit uses no earlier project code. The original generator training, descriptor selection and exhaustive graph enumeration are outside this replay. The demo uses only synthetic data.

Use v2.1.2 for refitting. It restores the library import order used to generate the archived predictions and adds a check of all 23 printed typed-PGD entries in Tables 1 and 2. The earlier [v2.1.1](https://github.com/cm-lll/CoRD/tree/v2.1.1) CPU replay remains valid. Its optional GPU refit could exceed the probability tolerance on PubMed. The estimator, two input archives and four tables are unchanged from [v2.1.2](https://github.com/cm-lll/CoRD/tree/v2.1.2). The [earlier release](https://github.com/cm-lll/CoRD/tree/v2.0.0) uses the same two input archives and estimator with an earlier table layout. The [eight-table version](https://github.com/cm-lll/CoRD/tree/v1.2.0) is preserved in [legacy/v1.2.0](legacy/v1.2.0). Its estimator and protocol differ. Use the top-level commands above for the current manuscript.
