# CoRD

**Measuring cross-relation discrepancy in generated heterogeneous graphs** · [v2.4.0](https://github.com/cm-lll/CoRD/tree/v2.4.0) · three main tables and sixteen appendix tables

CoRD compares one reference graph with one generated graph. It samples connected, induced five-node subgraphs with at least two edge types. It groups subgraphs by the shape of each relation layer, then measures how often the layers share nodes in different ways within each group.

- **B** measures the difference in group frequencies.
- **C** measures the contribution of alignment within groups.
- **J = B + C** estimates Jensen–Shannon divergence in bits for the local subgraph distributions. A zero score does not establish graph isomorphism.
- **matched** compares alignments after matching group frequencies. It is a separate diagnostic. **overlap** reports the common group mass.

## Reproduce the current manuscript

Use a clean Python 3.9 environment on Linux. From the repository root, verify the files and install the top-level requirements. The two archives contain older environment notes. Use the top-level versions for this release.

~~~sh
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
python -B replay.py
~~~

The replay runs offline on a CPU after installation. It verifies the two frozen archives and the new zero-discrepancy rule, recomputes sensitivity analyses and compares **159 data rows in 19 tables** with [current.json](tables/current.json). It reads derived data in temporary directories. The first stage also verifies historical outputs, so some progress messages refer to an earlier set of four main tables.

To additionally recompute scores from counts and saved classifier predictions, run the full version. To compare the data rows, row order, precision and boldface in a local manuscript, add the optional source path. The manuscript stays local. Omit that option if you have only the public materials. The checker reads the submitted LaTeX table layout and does not interpret prose, captions or mathematical derivations.

~~~sh
python -B replay.py --full
python -B replay.py --full --check-tex /path/to/sn-article.tex
~~~

| Current tables | What the offline code checks |
| --- | --- |
| 1–3 | Original samples, references 5–6, six estimators, controlled changes and fresh-sample ablations |
| B1 | Dataset ranges from reference summaries and [aggregated overlap checks](analysis/graph_aggregates.csv). Original node IDs are excluded. |
| C1–C4 | Profiles, HGEN by dataset, reference subsets and within-dataset paired ranges |
| C5–C7 | [Common and pairwise weights](analysis/check_sensitivity.py), generator profiles and additional generators |
| D1–D4 | Sampling budgets, [group weights and entropy limits](analysis/check_proposals.py), [mixed changes](analysis/check_mixture.py) and conditional corrections |
| D5 | [Paired Joint and CoRD estimates](analysis/joint_budgets.py) for the four nested budgets on the generated graphs and groups-only control, checked against the [eight aggregate rows](tables/joint_budgets.csv) |
| E1–E3 | Recorded times, acceptance and [medium-scale errors](analysis/check_medium.py) |

[Replay code](replay.py) · [Table construction](analysis/tables.py) · [Protocol](PROTOCOL.md) · [Main archive](review/CoRD-review-replay.zip) · [Appendix archive](appendix/CoRD-appendix-evidence.zip) · [Figure 3 data](tables/budget.csv)

The [paired checks](analysis/paired.py) enumerate all 16,384 ordered reference resamples for the two-reference subset. They keep every trial and generator output for the same reference together. The ranges describe reweighting the same references. The [single-group check](analysis/one_group.py) holds all remaining counts fixed. The [boundary test](analysis/boundary.py) covers identical histograms, including two and four draws per side, and checks all original penalties against the current mixing rule.

## What the controls show

CoRD corrects the group and alignment contributions separately. When only group frequencies change, the true alignment contribution is zero. At 24,576 draws per graph, CoRD reduces the mean spurious contribution from 0.0001262 bits with joint correction to 0.0000475 bits. Joint correction has lower error for same-graph samples and for some additional generators.

On references 5–6 the reduction in this groups-only control was 48.2%. The full chance correction alone further reduced spurious alignment scores. Mixing improved estimates of the node-sharing contribution on the main generated graphs relative to subtracting the full chance term.

Table D5 reuses the same samples at four budgets. With only group frequencies changed, CoRD reduced mean spurious attribution relative to Joint at 1,536, 6,144 and 24,576 draws per graph. At 144 draws CoRD gave a larger mean spurious contribution. On the generated graphs at that budget, it had lower mean absolute error for both C and J. These comparisons are descriptive. At 24,576 draws, CoRD and Joint had similar errors on generated graphs, with paired ranges for both MAE differences spanning zero on references 5–6.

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

Version 2.4.0 adds Table D5 and its numerical checks. The estimator, inputs and previous 18 tables are unchanged from v2.3.0.

Version 2.3.0 fixes the weight when both the empirical discrepancy and chance term vanish. This affects degenerate inputs. The archived benchmark scores agree with the new formula to numerical precision. In the single-group experiment the mean weights changed to 0.901 and 0.348 because three reports use the zero convention. The two input archives remain byte-identical to [v2.2.0](https://github.com/cm-lll/CoRD/tree/v2.2.0). Their standalone instructions, old TeX fragments and original logs describe the historical layout. The [legacy experiments](legacy/v1.2.0) have a separate protocol.
