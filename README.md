# CoRD

**Measuring cross-relation discrepancy in generated heterogeneous graphs** · [v2.5.0](https://github.com/cm-lll/CoRD/tree/v2.5.0) · [Tables 1–3, A1 and A2](tables/) · [Figure 1](#figure-1-recommendations-and-views)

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

After installation the replay runs offline on a CPU. It checks the Figure 1 example and both frozen archives, reproduces the sensitivity analyses and verifies **58 data rows in five tables** against [current.json](tables/current.json). It checks Figure A1 at four sample sizes. Archived diagnostics use earlier table numbers. All intermediate work goes into temporary directories. Keep Python assertions enabled.

To additionally recompute scores from counts and saved classifier predictions, run the full version. To compare the data rows, row order, precision and boldface in a local manuscript, add the optional source path. The manuscript stays local. Omit that option if you have only the public materials. The checker reads the submitted LaTeX table layout and does not interpret prose, captions or mathematical derivations.

~~~sh
python -B replay.py --full
python -B replay.py --full --check-tex /path/to/sn-article.tex
~~~

| Table | Rows | What the replay checks |
| --- | ---: | --- |
| 1 | 18 | Generated graph pairs. The first row of each panel uses the 112 pairs from references 5–6. Dataset rows and the last mean use all 336 pairs. |
| 2 | 7 | Same-graph samples, changes in group frequencies alone, alignment changes alone and weak alignment changes |
| 3 | 11 | Four combinations of corrections for B and C on original and fresh draws, then seven [comparisons of correction strength](analysis/check_sensitivity.py) |
| A1 | 14 | Two targets for each of seven generator settings. HGEN uses equal weights for training runs within each dataset. |
| A2 | 8 | [Joint and CoRD on nested samples](analysis/joint_budgets.py) at four sizes for all references and references 5–6, including the groups-only control |

[Replay code](replay.py) · [Table construction](analysis/tables.py) · [Protocol](PROTOCOL.md) · [Main archive](review/CoRD-review-replay.zip) · [Appendix archive](appendix/CoRD-appendix-evidence.zip) · [Figure A1 data](tables/budget.csv)

The [paired checks](analysis/paired.py) enumerate all 16,384 ordered reference resamples for the two-reference subset. They keep every trial and generator output for the same reference together. The ranges describe reweighting the same references. The [single-group check](analysis/one_group.py) holds all remaining counts fixed. The [boundary test](analysis/boundary.py) covers identical histograms, including two and four draws per side, and checks all original penalties against the current mixing rule.

## What the controls show

CoRD corrects the group and alignment contributions separately. When only group frequencies change, the true alignment contribution is zero. At 24,576 draws per graph, CoRD reduces the mean spurious contribution from 0.0001262 bits with joint correction to 0.0000475 bits. Joint correction has lower error for same-graph samples and for some additional generators.

On references 5–6 the reduction in this groups-only control was 48.2%. The full chance correction alone further reduced spurious alignment scores. Mixing improved estimates of the node-sharing contribution on the main generated graphs relative to subtracting the full chance term.

Table A2 reuses the same samples at four budgets. With only group frequencies changed, CoRD reduced mean spurious attribution relative to Joint at 1,536, 6,144 and 24,576 draws per graph. At 144 draws CoRD gave a larger mean spurious contribution. On the generated graphs at that budget, it had lower mean absolute error for both C and J. These comparisons are descriptive. At 24,576 draws, CoRD and Joint had similar errors on generated graphs, with paired ranges for both MAE differences spanning zero on references 5–6.

The correction used references 1–3 in development, and descriptor selection used references 1–4. References 5–6 avoid both steps, but may share nodes with other references. On these 112 pairs, the seven-dataset MAE reduction relative to typed-PGD is 74.2% for C and 50.3% for J. Relative to direct counting, the corresponding reductions are 8.11% and 14.96%. For C the reduction drops to 0.31% without Last.fm. [The post hoc analysis](appendix/sensitivity.py) repeats this calculation for every dataset omission. [The results](appendix/sensitivity.csv) cover all seven datasets, three reference subsets and four comparators.

## Figure 1. Recommendations and views

A user follows a critic who recommends film A. Films A and B share a genre. The user watches A in one pattern and B in the other. The [example](figure1.py) treats follows, recommends, watches and genre membership as four separate edge types. Each graph contains 1,000 disjoint five-node components, so every eligible set is one component.

| Exact counts or proportions | Reference | Generated |
| --- | ---: | ---: |
| All eligible subgraphs | 1,000 | 1,000 |
| Both illustrated patterns combined | 100 | 300 |
| Other subgraphs | 900 | 700 |
| Watches the recommended film | 75 | 75 |
| Watches the other film | 25 | 225 |
| Watches the recommendation among the two patterns | 75% | 25% |
| Recommended-film pattern among all subgraphs | 7.5% | 7.5% |

Run the exact check with the Python standard library.

~~~sh
python -B check_figure1.py
~~~

The remaining 900 and 700 subgraphs are unspecified in the paper. This example uses three additional types that preserve all four individual layer distributions. The illustrated group contributes 0.0286312 bits to C. The full values of B and J depend on how the other subgraphs are chosen. The two illustrated subgraphs have three and five spanning trees, respectively.

## Compare two graphs

The first command below compiles the sampler with g++ and C++17 on Linux. Its `figure1_exact` field gives the counts above. The estimates of B, C and J use 24,576 random draws with replacement per graph and may vary with the seed. The second command scores the saved histograms again.

~~~sh
python -B compare.py --demo --save-counts demo-counts
python -B cord/score.py demo-counts/reference.json demo-counts/generated.json
~~~

For new graphs use `python -B compare.py reference.txt generated.txt --seed 0`. Each file contains the node count and edge count on the first line, one integer type for every node on the second line and one edge per remaining line (`u v relation`). Node indices start at zero. Use consistent node types (0–15) and relation codes (1–30) across graphs. The sampler accepts simple undirected graphs without loops. If it cannot draw enough eligible sets within its proposal limit, it stops without a score. The optional `--save-counts` path must be a new directory.

With saved histograms, only Python is required. Each JSON object maps a comma-separated canonical key to a positive integer multiplicity. The key contains five sorted node types followed by the ten upper-triangular edge codes in row order (zero denotes an absent edge). Use the lexicographically smallest encoding over type-preserving permutations. Both histograms must have the same positive total. See [the estimator](cord/estimator.py) and [group definitions](cord/forms.py).

## Refit typed-PGD

[Independent refit instructions](refit/README.md) include a separate dependency list, the expected checkpoint digest and checks for both individual predictions and table-level results. Run the CPU replay above to reproduce the archived results without a GPU.

## Reproduction scope and versions

The archive includes derived counts, saved estimates, held-out predictions and timing records. Replay does not retrain generators or classifiers, rebuild the exact graph census or benchmark new hardware. Raw graphs and third-party model weights are excluded. Obtain them separately under the providers' terms for independent training. The [standalone typed-PGD workflow](refit/README.md) can refit the classifier directly from the archived descriptors and fold counts using a separate CUDA environment and the licensed TabPFN checkpoint. The fit uses no earlier project code. The original generator training, descriptor selection and exhaustive graph enumeration are outside this replay. The demo uses only synthetic data.

Version 2.5.0 aligns the replay with the five tables and the recommendation example. The estimator, experimental draws, saved predictions and both frozen ZIP archives are unchanged. The [previous release](https://github.com/cm-lll/CoRD/tree/v2.4.0) retains the longer manuscript's 19-table layout and the earlier illustration.

In the current estimator the weight on the correction under equality is one whenever the empirical divergence does not exceed the chance term, including when both are zero. The archived records predate that explicit zero convention. The [boundary check](analysis/boundary.py) verifies its effect on degenerate inputs and agreement on the recorded benchmark scores.
