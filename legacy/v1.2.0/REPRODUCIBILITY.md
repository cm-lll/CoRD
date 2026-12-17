# CoRD reproducibility guide

CoRD stands for Cross-Relation Discrepancy. The archived field `combined` identifies the CoRD estimate in the main comparison. The original plans in studies 03 and 04 use the working name RelScope. We leave those files intact so that the recorded protocol checksums remain verifiable.

## What the scores measure

Select a connected induced five-node set uniformly among those containing at least two relations. Two outcomes belong to one group if their layers agree up to separate type-preserving node permutations. Their full arrangement agrees if one common permutation works for all layers.

The Jensen–Shannon divergence in bits between the two local distributions is **J = B + C**. The group term **B** measures changes in how often the individual layer structures occur together. A particular way for the layers to share nodes is an alignment. The alignment term **C** measures the contribution of changes in alignment frequencies within groups. Both terms can reflect cross-relation dependence. If a group has frequencies r and s, its contribution to C is the divergence between the conditional arrangement distributions with real-source weight r/(r+s), multiplied by (r+s)/2. A group seen under only one source contributes zero to C under those distributions.

**C_matched** gives both sources the same group law. Each group receives mass proportional to min(r,s), normalized by the sum of these minima (the overlap). This comparison uses equal source weights within each group. It is undefined at zero overlap. Do not add this quantity to B.

The sample-based interface reports two observation settings.

- **Retained** keeps the joint counts for 24,576 initial draws per graph. `retained_direct` uses empirical distributions. `retained_half` uses a half-count correction for within-group estimation.
- **Conditional** uses the first stage to estimate group frequencies. The estimator receives up to 144 conditional observations per side for a target, in three rounds of 48. The observed and matched targets are separate runs. A guard can suppress a weak signal. Review `status` and `guard_passed` alongside the estimate. Missing support in a sample can also produce a zero estimate.

The first setting has access to many more arrangements. Comparisons with a refitted classifier use the same limited conditional draws. In the post hoc total analysis, methods share the estimate of B and differ in the estimate of C. These errors do not measure the accuracy of an estimator for a population of whole graphs.

## Study inputs and dependencies

The release includes sufficient numerical inputs to run the following checks locally. The commands in the root README use one process per study and support limited parallelism within individual steps. Some historical scripts update their CSV files in place. Use the root entry point, which works on temporary copies.

| Paper table | Input and operation | Where to inspect |
| --- | --- | --- |
| 1 | Reference sizes and exact local targets for the thresholded CP comparison | [Seven datasets](studies/02-seven-datasets/README.md) |
| 2 | Mean alignment scores and two controls from the three-round reports | [Seven datasets](studies/02-seven-datasets/README.md) |
| 3 | Three-round conditional comparison, observed and matched group frequencies | [Seven datasets](studies/02-seven-datasets/README.md) |
| 4 | Census targets, generator comparisons and post hoc local totals | [Generator replay](studies/04-new-generators/README.md) and [total_local.py](total_local.py) |
| 5 | HGEN checks for IMDB and PubMed with outputs grouped by training run | [HGEN and access](studies/03-counts-and-HGEN/README.md) |
| 6 | Paired resampling and sensitivity to omitting one dataset or setting | [Robustness](studies/05-scale-robustness/README.md) |
| 7 | Observation budget and recorded CPU cost | [HGEN and access](studies/03-counts-and-HGEN/README.md) |
| 8 | Sparse sampling on larger graphs and checks against a larger sample | [Scale checks](studies/05-scale-robustness/README.md) |

The study IDs follow the original archive. Table 2 uses study 02, with kind=current and k=3. For the observed and matched targets we average within reference and then within dataset, taking all datasets equally. For each zero target we average all reports. Both summaries are checked against the archived main.csv and main_zeros.csv. Each score compares one pair of fixed graphs or one pair of control distributions.

For the seven datasets, the numerical inputs derive from ACM, DBLP, Hetionet, IMDB, Last.fm, MovieLens and PubMed. Each supplies six reference graphs. References can overlap. In study 04, CP with a top-edge-count rule, RESCAL, variational reconstruction and a binary configuration model each contribute two outputs per reference, for 336 planned outputs. The 84 deterministic autoencoder outputs are exploratory. These settings reuse references. Resample at reference level for the corresponding sensitivity checks.

The replay starts from stored numerical observations including local census histograms, sampled counts, targets, model probabilities and timing records, depending on the study. It checks predictions and refits downstream combinations where their inputs are available. Original graph extraction, generator training, third-party classifier fitting and hardware timings are outside the replay. Repeating those stages requires access to the upstream datasets, implementations and trained assets under their own terms. The paper identifies the source publications. [Generator notes](studies/04-new-generators/README.md) include the upstream TenGAN revision. Historical protocol scripts are supplied for inspection and can refer to dependencies outside this distribution. The demo accepts two local graphs independently of those assets.

## Audit trail

- `replay.py --check-only` verifies the file digests in the top-level `SHA256SUMS`. Each study also has its own manifest. Internal protocol hashes record the original design or runs. They can differ from packaged file digests.
- `tables.py` builds the eight CSV tables. Only after computation does it read `paper_values.csv`, the printed values and ranges for comparison. Row indices start at zero. The numeric tolerance is half a unit in the last printed place plus a floating-point allowance. String ranges must agree exactly.
- `outputs/total-local/joint-by-report.csv` contains the post hoc analysis, including the exploratory outputs. The four-setting mean absolute errors for total local JS are approximately 0.00871 bits for typed PGD and 0.00561 bits for CoRD. Keeping all initial observations with half-count smoothing gives 0.00308 bits under the richer observation setting.
- Keep per-study logs if reporting an error. Check the pinned Python packages and the first failed step. To modify an experiment, work in a separate copy and keep an unchanged release for verification. For precise citations use the version tag and commit hash.
