# Shared inputs for Table 1 and Figure 3

Run `python -B replay.py --full` at the repository root. The CPU replay starts from derived subgraph counts, feature matrices and out-of-fold predictions. Each estimator sees only the sampled observations and the inputs specified below. Exact counts supply targets or a distribution to sample from. They never enter a classifier fit.

## Estimation in bits

Seven datasets each contribute six references, eight generated graphs per reference and three trials per pair (336 pairs, 1,008 trials). The historical trial identifiers for the main pairs are 0, 3 and 6. Match by dataset, graph-pair tag and trial, with control included when linking controls. All four classifiers use the same three folds with 8,192 draws from each source per fold. Hold out each fold in turn. Duplicate observations retain their counts.

[Kernel fitting](../analysis/kernel_fit.py) refits three logistic classifiers (inverse penalty strength 1, free intercept). GKLR-WL uses a linear kernel on normalized features from three rounds initialized with node types. Orbit-KLR uses untyped orbit counts through four nodes and sets the kernel to zero across groups. Typed GIN-KLR uses a fixed random embedding of typed nodes and edges. These last two average Gaussian kernels with width factors 0.1, 0.5, 1, 2, 5 and 10 times the root mean squared distance between real training draws. GIN scaling uses the real training fold union. Typed-PGD uses the archived held-out predictions. See the [separate refit instructions](../refit/) for Tables 1 and 2.

For all four classifiers, add 1 to the mean base-two log probability of the correct source after flooring probabilities at 1e-10. Clip the result to [0,1] for J. For B, average predicted real-source probabilities within each group, pooling both sources and all held-out draws with multiplicity. Rescore with the group mean or its complement according to source and clip to [0,J]. Set C = J − B. This common decomposition is an adaptation for this study.

- `generated.csv.gz` contains trial estimates of J, B and C for the three refitted classifiers. Their fold counts and type keys are in the existing typed-PGD archive inside the [review ZIP](../review/CoRD-review-replay.zip).
- `generated_gaps.csv` compares CoRD with six baselines on references 5–6. Positive gains indicate lower MAE for CoRD. Error differences and reference-resampling endpoints are in millionths of a bit. The replay enumerates all 16,384 ordered reference resamples, checks dataset wins, and repeats percentage comparisons without Last.fm.
- `features/` contains typed GIN embeddings, sparse WL matrices, indices into a shared topology table and untyped orbit, spectral and GIN features. The GIN features use seed 42. Canonical keys encode types and edges on five positions. They contain no original vertex identifiers.

## Graded permutations

[reorder](../analysis/permutation.py) accepts arrays of node types, endpoint-type pairs per layer, edges and edge labels. It chooses the layer with the largest edge count (lowest index on ties). For each endpoint type, order all nodes of that type once, including isolates. At each rate take the prefix of length floor(n × rate / 100 + 0.5). For lengths below two keep the identity. Otherwise reject permutations with fixed points until none remain. Start each intervention from the original layer. The selected sets are nested but the permutations can differ. Inversion recovers the original layer. The other layers stay fixed.

The seed tuple is (dataset index in [BANKS](../analysis/external.py), reference 1–6, replicate 0–2). Random streams use NumPy's default_rng with prefix [20261224, 9817, *seed]. Suffixes are [type, 1] for node ordering and permutation, [2] for one shared reference sample per path, [3, rate] for independent comparison draws including at zero, and [4, rate, side] for splitting each side into three folds.

- `paths.csv` gives the chosen layer, edge count, eligible and moved node counts, and fraction of original edges replaced in that layer. Each rate is a percentage of eligible nodes. Different rates need not induce ordered changes in J. Changes in connectivity can affect both B and C.
- `permutations/*.json.gz` lists reference, replicate, rate and exact type histogram after reordering. Each NPZ contains canonical keys, sparse offsets and indices, fold counts and held-out typed-PGD probabilities. The public replay reconstructs draws and folds from these histograms and checks all 756 trials. Repeating the interventions on the original graphs requires access to those graphs.
- `controlled.csv.gz` provides all 756 trials plus 1,008 weak and 1,008 full within-group interventions from the original study. Level −1 denotes the latter two controls. Their fold counts are in the original archive. See the [panel guide](../figure3/) for pairing.

## Scores on their own scales

[Score reconstruction](../analysis/external.py) uses the total CoRD and typed-PGD scores. Orbit-MMD uses untyped orbit counts. Spectral-MMD uses 200 normalized Laplacian spectrum bins. Typed GIN-MMD uses the typed embeddings. Each MMD score is the largest diagonal-excluded squared estimate over the six width factors above, scaled by the cross-source root mean squared distance. Negative estimates are allowed. GIN-FD uses degree-based random embeddings and the Fréchet distance between fitted Gaussians. GIN scaling uses the reference sample. Small eigenvalues can make GIN-FD sensitive to the linear algebra library. The replay allows an absolute difference of 0.00003 for this score and 1e-9 for the other trial scores. Paired outcomes and all reported percentages are checked separately.

The archive excludes raw graphs, original node labels, trained networks and licensed model weights. It does not retrain generators, rerun descriptor selection or regenerate embeddings.
