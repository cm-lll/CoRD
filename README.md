# CoRD

**Measuring cross-relation discrepancy in generated heterogeneous graphs** · [v2.2.0](https://github.com/cm-lll/CoRD/tree/v2.2.0) · four main tables and four appendix tables

CoRD compares one reference graph with one generated graph. It samples connected, induced five-node subgraphs with at least two edge types. It groups subgraphs by the shape of each relation layer, then measures how often the layers share nodes in different ways within each group.

- **B** measures the difference in group frequencies.
- **C** measures the contribution of alignment within groups.
- **J = B + C** estimates Jensen–Shannon divergence in bits for the local subgraph distributions. A zero score does not establish graph isomorphism.
- **matched** compares alignments after matching group frequencies. It is a separate diagnostic. **overlap** reports the common group mass.

## Reproduce Tables 1–4, B1–B2 and C1–C2

Use Python 3.9 in a clean environment. Run the following from the repository root. After installation both checks run offline on a CPU.

```sh
python -m pip install -r requirements.txt
python -B replay.py
python -B replay.py --full
```

The first replay checks both archives, the frozen estimator and boundary cases. It aligns 4,158 reports and reconstructs the numerical rows for Tables 1–4. It links all 1,008 natural reports to the appendix, checks sampling and sensitivity calculations, verifies Tables B1–B2 and C1–C2, and aggregates the timing observations for Section 4.6. The full replay also computes scores from saved counts and held-out classifier probabilities. Both use temporary directories and leave the archive unchanged. A floating-point difference at zero in an auxiliary diagnostic is reported and checked against both sets of per-report values, as described in [the guide](review/INSTRUCTIONS.md).

| Paper results | Checked files |
| --- | --- |
| Table 1 · Natural generator outputs | [Dataset rows](tables/bydata.tex), [generator breakdown](tables/generator.csv) |
| Table 2 · Controlled changes | [Controls](tables/controls.tex) |
| Table 3 · Contributions of the two corrections | [Ablation](tables/ablation.tex) |
| Table 4 · Additional generator settings | [Additional outputs](tables/extra.tex) |
| Section 4.6 · Sampling and scoring time | [Original timing summary](review/timing.txt), [additional measurements](appendix/README.md) |
| Appendix A · Sampling | [Five-node enumeration and 42-reference comparison](appendix/check.py) |
| Tables B1 and B2 · Subsets and reference intervals | [Subset and paired checks](appendix/check.py), [sensitivity results](appendix/sensitivity.csv) |
| Tables C1 and C2 · Computational cost | [Medium graphs and timing data](appendix/CoRD-appendix-evidence.zip) |

The four main tables contain 80, 35, 16 and 30 numeric results, respectively. The [table renderer](review/manuscript_tables.py) and [aggregation script](review/verify_tables.py) are mirrored from the ZIP. Use the extracted ZIP to run them directly. The [sample-size curve](tables/budget.csv) corresponds to Figure 3. Joint correction is retained in the underlying files and in Table 4.

If you have the current manuscript source, you can also verify all eight table bodies locally. The manuscript is not distributed here.

~~~sh
python -B replay.py --check-tex path/to/sn-article.tex
~~~

[Experimental protocol](PROTOCOL.md) · [Main ZIP](review/CoRD-review-replay.zip) · [Main replay guide](review/INSTRUCTIONS.md) · [Appendix ZIP](appendix/CoRD-appendix-evidence.zip) · [Appendix guide](appendix/README.md) · [Checksums](SHA256SUMS)

Both ZIPs are bundled with this version. Use the top-level replay for the combined checks. For a separate appendix replay, extract the appendix ZIP into an empty directory and follow its README. The scripts displayed in the appendix folder mirror the files in that ZIP and require the extracted data.

## What the controls show

CoRD corrects the group and alignment contributions separately. Where only group frequencies change, the true alignment contribution is zero. In this control CoRD reduces the mean spurious contribution from 0.0001262 bits with joint correction to 0.0000475 bits. Joint correction has lower error for same-graph samples and for some additional generators.

The correction used references 1–3 in development, and descriptor selection used references 1–4. References 5–6 avoid both steps, but may share nodes with other references. On these 112 pairs, the seven-dataset MAE reduction relative to typed-PGD is 74.2% for C and 50.3% for J. Relative to direct counting, the corresponding reductions are 8.11% and 14.96%. For C the reduction drops to 0.31% without Last.fm. [The post hoc analysis](appendix/sensitivity.py) repeats this calculation for every dataset omission. [The results](appendix/sensitivity.csv) cover all seven datasets, three reference subsets and four comparators.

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

Version 2.2.0 adds the appendix records and checks, including the post hoc dataset analysis. It retains the estimator, main archive and GPU refitting procedure of [v2.1.2](https://github.com/cm-lll/CoRD/tree/v2.1.2). The [legacy workflow](legacy/v1.2.0) uses a different estimator and protocol. Follow the commands above for the current manuscript.
