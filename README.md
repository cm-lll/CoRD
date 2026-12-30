# CoRD

**Measuring cross-relation discrepancy in generated heterogeneous graphs** · [v2.7.3](https://github.com/cm-lll/CoRD/tree/v2.7.3) · [Tables 1, 2, A1 and A2](tables/) · [Figure 3](figure3/) · [Figure 4](figure4/) · [Figure A2](figure_a2/) · [Figure 1](#figure-1-recommendations-and-views)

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

After installation the replay runs offline on a CPU. It checks the Figure 1 example, both panels of Figures 3 and 4 and both frozen archives, reproduces the sensitivity analyses and verifies **47 data rows in four tables** against [current.json](tables/current.json). It checks Figure A1 at four sample sizes and verifies the paired rankings and errors in Figure A2. Archived diagnostics use earlier table numbers. All intermediate work goes into temporary directories. Keep Python assertions enabled.

Full replay refits Orbit-KLR, GKLR-WL and Typed GIN-KLR from saved features and folds. It reconstructs the 756 permutation trials, including the independent draws at 0%, and checks native scores for 2,772 trials. It recomputes CoRD and typed-PGD using counts and archived out-of-fold predictions. Set `CORD_JOBS=1` to reduce memory use during refits (default 4 workers). [Inputs and protocol](experiments/)

The optional manuscript check reads a local LaTeX source. It compares all four tables including row order, rounding and boldface, and checks the inclusions of Sensitivity.pdf, Ablation.pdf and SensitivityChecks.pdf. Numerical checks use the plotted data. They do not parse rendered graphics or prose. Omit the source argument when using just the public release.

~~~sh
python -B replay.py --full
python -B replay.py --full --check-tex /path/to/sn-article.tex
~~~

| Table | Rows | What the replay checks |
| --- | ---: | --- |
| 1 | 18 | Generated graph pairs. The first row of each panel uses the 112 pairs from references 5–6. Dataset rows and the last mean use all 336 pairs. |
| 2 | 7 | Same-graph samples, changes in group frequencies alone, alignment changes alone and weak alignment changes |
| A1 | 14 | Two targets for each of seven generator settings. HGEN uses equal weights for training runs within each dataset. |
| A2 | 8 | [Joint and CoRD on nested samples](analysis/joint_budgets.py) at four sizes for all references and references 5–6, including the groups-only control |

[Replay code](replay.py) · [Table construction](analysis/tables.py) · [Protocol](PROTOCOL.md) · [Main archive](review/CoRD-review-replay.zip) · [Appendix archive](appendix/CoRD-appendix-evidence.zip) · [Figure A1 data](tables/budget.csv)

The [paired checks](analysis/paired.py) enumerate all 16,384 ordered reference resamples for the two-reference subset. They keep every trial and generator output for the same reference together. The ranges describe reweighting the same references. The [single-group check](analysis/one_group.py) holds all remaining counts fixed. The [boundary test](analysis/boundary.py) covers identical histograms, including two and four draws per side, and checks all original penalties against the current mixing rule.

## Figure 3. Graded permutations and matched changes

Use the six native scores to compare stronger and weaker interventions **within** each method. A tie earns half credit. This test measures ordering, whereas Table 1 measures errors in bits. The [paired results](figure3/) include each dataset, the smaller reference subset and an unclipped typed-PGD diagnostic.

~~~sh
python -B -m analysis.figure3 --out outputs/paired
python -m pip install -r figure3/requirements.txt
python -B -m analysis.figure3 --out outputs/sensitivity --plot
~~~

## Figure 4. Ablation study

To export both panels from the archived trials, choose a new output directory. The standard replay already verifies all 37 underlying MAEs, 12 bars and 14 points. Only drawing the figure needs the additional packages.

~~~sh
python -B -m analysis.figure4 --out outputs/numbers
python -m pip install -r figure4/requirements.txt
python -B -m analysis.figure4 --out outputs/chart --plot
~~~

The last command saves both CSVs, a vector PDF and an editable SVG. Use Liberation Sans for the manuscript layout. [Panel data and reading guide](figure4/) · [Calculations](analysis/figure4.py) · [Plot code](analysis/plot_figure4.py)

## Figure A2. Ranking and estimation

[Panel data and instructions](figure_a2/) · [Calculations](analysis/figure_a2.py) · [Plot code](analysis/plot_figure_a2.py)

Figure A2 compares all six methods in Table 2 on Figure 3's trials. At 10% permutation, Direct ranks more pairs correctly than CoRD under the half-credit rule, yet its total divergence MAE is about eleven times as large. The panels report both outcomes.

~~~sh
python -m pip install -r figure_a2/requirements.txt
python -B -m analysis.figure_a2 --out outputs/a2-verified --plot
~~~

## What the controls show

CoRD corrects the group and alignment contributions separately. When only group frequencies change, the true alignment contribution is zero. At 24,576 draws per graph, CoRD reduces the mean spurious contribution from 0.0001262 bits with joint correction to 0.0000475 bits. Joint correction has lower error for same-graph samples and for some additional generators.

On references 5–6 the reduction in this groups-only control was 48.2%. The full chance correction alone further reduced spurious alignment scores. Mixing improved estimates of the node-sharing contribution on the main generated graphs relative to subtracting the full chance term.

Table A2 reuses the same samples at four budgets. With only group frequencies changed, CoRD reduced mean spurious attribution relative to Joint at 1,536, 6,144 and 24,576 draws per graph. At 144 draws CoRD gave a larger mean spurious contribution. On the generated graphs at that budget, it had lower mean absolute error for both C and J. These comparisons are descriptive. At 24,576 draws, CoRD and Joint had similar errors on generated graphs, with paired ranges for both MAE differences spanning zero on references 5–6.

The correction used references 1–3 in development, and descriptor selection used references 1–4. References 5–6 avoid both steps, but may share nodes with other references. On these 112 pairs, the seven-dataset MAE reduction relative to typed-PGD is 74.2% for C and 50.3% for J. Relative to direct counting, the corresponding reductions are 8.11% and 14.96%. For C the reduction drops to 0.31% without Last.fm. [The post hoc analysis](appendix/sensitivity.py) repeats this calculation for every dataset omission. [The results](appendix/sensitivity.csv) cover all seven datasets, three reference subsets and four comparators.

## Figure 1. Recommendations and views

A viewer watches one of two films showing at the same cinema. A friend recommends either the same film or the other one. The red brackets in Figure 1 mark the group containing these two patterns. In the gray diagrams the friend has a different node type, so those subgraphs fall outside the group.

| Proportion | Reference | Generated |
| --- | ---: | ---: |
| Selected group among all sampled subgraphs | 75% | 50% |
| Same-film pattern within the selected group | 1/3 | 1/2 |
| Highlighted pattern among all sampled subgraphs | 25% | 25% |

The group becomes less frequent while the same-film pattern becomes more frequent within it. The changes cancel because 75% × 1/3 = 50% × 1/2 = 25%. This is the highlighted pattern shown in Figure 2.

~~~sh
python -B check_figure1.py
~~~

The [synthetic demo](figure1.py) uses 100 disjoint five-node components per graph to realize these proportions. Each component is one eligible subgraph. The total is a convenient choice for the demo. The check also verifies the proportions at the four equal units shown in each row of Figure 1. It tests the layer structures, the three and five spanning trees of the same-film and different-film patterns, and the selected group's weights (0.625 and 0.60). The reported divergence uses the gray pattern for the remaining mass.

## Compare two graphs

The first command below compiles the sampler with g++ and C++17 on Linux. Its `figure1_exact` field gives the synthetic counts and corresponding shares. The estimates of B, C and J use 24,576 random draws with replacement per graph and may vary with the seed. The second command scores the saved histograms again.

~~~sh
python -B compare.py --demo --save-counts demo-counts
python -B cord/score.py demo-counts/reference.json demo-counts/generated.json
~~~

For new graphs use `python -B compare.py reference.txt generated.txt --seed 0`. Each file contains the node count and edge count on the first line, one integer type for every node on the second line and one edge per remaining line (`u v relation`). Node indices start at zero. Use consistent node types (0–15) and relation codes (1–30) across graphs. The sampler accepts simple undirected graphs without loops. If it cannot draw enough eligible sets within its proposal limit, it stops without a score. The optional `--save-counts` path must be a new directory.

With saved histograms, only Python is required. Each JSON object maps a comma-separated canonical key to a positive integer multiplicity. The key contains five sorted node types followed by the ten upper-triangular edge codes in row order (zero denotes an absent edge). Use the lexicographically smallest encoding over type-preserving permutations. Both histograms must have the same positive total. See [the estimator](cord/estimator.py) and [group definitions](cord/forms.py).

## Refit typed-PGD

[Independent refit instructions](refit/README.md) include a separate dependency list, the expected checkpoint digest and checks for both individual predictions and table-level results. Run the CPU replay above to reproduce the archived results without a GPU.

## Reproduction scope and versions

The archive includes derived counts, saved estimates, held-out predictions and timing records. CPU replay does not train generators or TabPFN, rebuild the exact graph census or benchmark new hardware. Raw graphs and third-party model weights are excluded. Obtain them separately under the providers' terms for independent training. The [standalone typed-PGD workflow](refit/README.md) can refit the classifier directly from the archived descriptors and fold counts using a separate CUDA environment and the licensed TabPFN checkpoint. The fit uses no earlier project code. The original generator training, descriptor selection and exhaustive graph enumeration are outside this replay. The demo uses only synthetic data.

Version 2.7.3 adds Figure A2, the two underlying CSVs, a standalone plotting command and numerical verification in the main replay. It reuses the released observations without changing the estimator or the four tables.

Version 2.7.2 expresses the film example in Figures 1 and 2 as proportions and checks that the same shares hold at two sample sizes. The synthetic graphs, estimator and benchmark results are unchanged.

Version 2.7.1 fixes the Table 1 column used by the optional typed-PGD refit checker. CPU replay now tests all 25 typed-PGD cells through that checker as well. The results and estimator are unchanged.

Version 2.7.0 adds three classifier adaptations in Table 1 and the graded permutation and matched comparisons in Figure 3. The ablation chart is now Figure 4. The estimator and two historical ZIPs are unchanged from [v2.6.0](https://github.com/cm-lll/CoRD/tree/v2.6.0).

In the current estimator the weight on the correction under equality is one whenever the empirical divergence does not exceed the chance term, including when both are zero. The archived records predate that explicit zero convention. The [boundary check](analysis/boundary.py) verifies its effect on degenerate inputs and agreement on the recorded benchmark scores.
