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

## Mapping to the four tables

The two primary columns of interest are C (alignment contribution) and J (total local divergence). All errors are mean absolute errors in bits. For Tables 1 and 2, report the exact target separately and compare typed-PGD, direct counting, half-count smoothing and CoRD. Retain the other estimators in the CSV files for the ablations. Table 3 varies the group and alignment corrections on the original and resampled draws from the same graph pairs. Table 4 compares five estimators on additional generators. The classifier was not evaluated on those additional panels. Section 4.6 reports timings in the text.

The four LaTeX fragments run from the first midrule to the last data row. They exclude captions, column headings and the bottom rule. The optional local manuscript check compares these fragments in order, including precision and emphasis. It does not transmit the manuscript or include it in the repository.
