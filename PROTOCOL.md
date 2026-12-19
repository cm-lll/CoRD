# CoRD experimental protocol

This note records implementation details of the graph pairs and scores used in Section 4. Tables and figures can be checked from the archived observations. New generator fits and exact graph enumeration require the original datasets and implementations.

## Reference graphs

Each dataset supplied six 192-node induced graphs. A separate preliminary graph provided target counts per node type. Expansion proceeded from a seed, favoring neighboring nodes of types below target, with restarts when necessary. Some references share nodes. Of the 42 references, 39 were connected. Eligibility requires connectivity of the sampled five-node set. See reference_stats.csv for graph sizes, tables/data.tex for ranges and per-dataset targets, and tables/generator.csv for the four generator settings.

## Generator settings

- The TenGAN variants use canonical polyadic (CP) and RESCAL (R) factorization, rank 8, width 32, batches of 4 and 128 training steps per fit. We applied a common permutation within each node type across relations and a gradient penalty of 10. Adam learning rates were 0.001 for the generator and 0.0001 for the discriminator. Two fit seeds were paired between the variants. For each relation we retained the highest-scoring allowed edges to match the reference edge count. A separate CP check used a score threshold of 0.1, including ties. One of 168 thresholded outputs lacked eligible sets.
- The typed variational graph autoencoder uses relation-specific neighbor means, hidden width 32 and 16 Gaussian coordinates per node. The decoder for each relation is diagonal bilinear with an intercept. We minimized Bernoulli reconstruction loss plus divergence from a standard normal for 300 Adam steps at 0.01. Two fits each gave a posterior draw followed by independent edge draws. The auxiliary graph autoencoder used latent means with a squared-norm penalty of 0.01.
- The binary configuration model fits each relation separately. The log odds for an allowed edge between nodes i and j are the sum of their parameters. The optimization minimizes the negative log likelihood plus 0.00005 times the squared parameter norm. One fit gives two independent draws on each small reference. For large graphs, nodes of equal type and degree within a relation shared a parameter, with multiplicity weights on the likelihood and penalty. We fixed one output for the five sampling runs.
- All outputs preserve node types and exclude loops and incompatible endpoints. For the additional HGEN check, the IMDB and PubMed subsets have nine and sixteen fits, respectively. Each fit supplied two outputs. Errors were averaged within each fit before averaging over fits and giving both datasets equal weight.

## Descriptor selection and scoring

We fixed one descriptor per dataset before refitting the classifier at the main sampling budget. Candidates were four-node orbits, typed graphlets, clustering, degrees, spectra and random graph neural network embeddings. Earlier descriptor selection pooled four batches of 48 observations per source from references 1–4 and earlier CP outputs. We selected the largest mean of the four stratified fold distances after taking the square root of the clipped score in each fold. These references overlap the evaluation set. Their historical CP outputs differ from the current outputs.

For each report we randomly split the 24,576 draws from each graph into three equal folds. Each fold used 16,384 observations per source for training. Each draw received one out-of-fold prediction. The group mean uses predictions from both sources and all folds of the same report, weighted by multiplicity. The group score is clipped between zero and the total score. The remainder is the alignment estimate. This decomposition and the adaptation to typed subgraphs are specific to the current comparison.

Repeated rows retain their multiplicities. With row fingerprints off, the attention implementation replaces k identical copies of a key and value by one copy with ln(k) added to its logit. In 35 checks using 512 observations per side, the difference from the uncompressed computation in the total score before clipping was below 0.000001 bit. The default fingerprint check used standard attention on all three folds for the first report of the first TenGAN-CP output on reference 4 in each dataset.

The optional refitting workflow in [refit/README.md](refit/README.md) starts from these fixed features and fold counts. The CPU replay recomputes the scores from stored predictions.

## Checks and interpretation

For the first report on each of 336 graph pairs, exchanging the two inputs changed the scores by less than 2e-16 bit. Replacing the large-range approximation by exact summation changed the total estimate by at most 0.0000055 bits and its MAE by less than 0.0000001 bit. See the frequency archive for the numerical checks.

For the weak-control zero counts use expected/reports.csv.gz in the classifier archive. Select control equal to weak and count exact zeros in pgdC and cordC separately. All 1,008 values of C are positive. The reports use repeated samples from fixed graph pairs. These counts are descriptive.

The timing files record CPU times for sampling and exact enumeration separately. The 393,216-draw comparison on larger graphs is a check of agreement across budgets. The exact target is unknown there.

## Current paper and version history

Tables 1–3 cover generated graphs, controls and ablations. The additional generator settings appear in C7. Paired comparisons, generator profiles and matching checks appear in C1–C6. D1–D5 cover budgets and sensitivity. E1–E3 report runtime and accuracy for larger graphs. Refer to [the replay map](README.md) for the individual scripts. The three main tables express errors in millionths of a bit. Profiles and the direct scorer use bits.

For HGEN, we used an earlier test split with nine fits per dataset and seven additional fits on PubMed. Within each dataset the 192-node reference and embeddings stayed fixed across fits. Each fit had 3,750 discriminator updates, 750 generator updates and the same two assembly seeds. All 50 outputs were complete simple graphs with eligible subgraphs. These are conditional checks on two references.

The stored scores precede the explicit convention at D = R0 = 0. The current estimator sets the weight on R0 to one for D <= R0, including equality at zero. With fixed group correction and the same cap, mixing preserves the zero set of the full alignment chance correction. The empirical threshold used to tabulate positive scores is 1e-12 bit. This threshold is a numerical tolerance, never a significance test.

In the mixed-change check, each shared group's two alignment distributions are interpolated toward their group-mass-weighted average, keeping group probabilities unchanged. The mixing strengths are 0, 0.25 and 1, with three independent draws per pair and strength. The common-weight check uses the minimum group probability across the reference and four outputs, normalized once per reference. The two checks reuse the original data and are exploratory.

The reference-specific ranges in Table C4 use 20,000 reference resamples. The two-reference diagnostic in the text enumerates all ordered draws with replacement. Each dataset contributes 4 ordered draws, so there are 4^7 equally weighted outcomes. Positive differences are baseline MAE minus CoRD MAE. The first stage of replay also verifies the older Monte Carlo summaries for the subset.

The optional manuscript check compares only the numerical rows and their labels in the current table layout. Archived TeX fragments and logs use historical table numbers and precision. No paper source is included or sent to a service.

## Four sampling budgets in Table D5

This post hoc comparison adds Joint to the same nested samples used for Figure 3. Each of the 336 original pairs contributes three trials on the generated graph and three in the groups-only control. For the latter, keep the observed group totals and redraw within-group types under a common distribution as in Table 2. Use the archived random seeds and draw 24,576 observations per side with replacement, then successively thin each sample without replacement to 6,144, 1,536 and 144 observations. Nesting keeps the methods paired. It does not add independent graphs or trials.

For each of 8,064 sample pairs, apply the group correction to the full type counts for Joint. Subtract the same corrected B used by CoRD and clip the residual at zero. Retain Joint's original total even if the residual is clipped. For the null-only comparison, subtract the entire conditional chance term from the empirical C, then clip to the same interval as CoRD. A zero target for C makes its absolute error equal to the spurious contribution. Positive scores alone are not significance tests.

The script checks the 2,016 main-budget Joint scores against the archived values and all four budgets against the original targets and CoRD estimates. It averages absolute errors over the balanced trials and outputs within each reference, then equally over references and datasets. The second panel uses the subset of 112 graph pairs from references 5–6. All errors are in millionths of a bit. No budget was selected from the results.
