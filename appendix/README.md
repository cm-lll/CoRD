> **Historical archive.** The table numbers, dependencies and standalone commands below describe the original inputs. Use the [current replay instructions](../README.md) for v2.4.0 and the current manuscript.

# CoRD appendix evidence

This companion to [CoRD v2.2.0](https://github.com/cm-lll/CoRD/tree/v2.2.0) provides the post hoc checks in Appendices A–C and the added paragraphs of Sections 4.2, 4.4–4.6. It uses derived type counts and timing observations. No original graphs, node IDs, model weights, account details or predictions for individual people are included.

## Offline replay

For the standalone check, extract CoRD-appendix-evidence.zip into an empty directory. The scripts displayed on GitHub are copies for inspection. Run the commands below in the extracted directory using a clean Python 3.9 environment with assertions enabled. The full repository also supports a single replay command from its root.

~~~sh
python -m pip install -r requirements.txt
python -B check.py
~~~

The default run checks file digests, the five-node combinatorics and the 42-graph sampling comparison. It reaggregates the paired reference comparisons, verifies the exact targets and missed contributions for 336 original pairs, rescores the 100 medium-size trials, checks a separate 40-graph sampling run and recomputes the scoring-time summaries. The measured times are records from the experiment. Replaying a timing table cannot reproduce wall times on a different machine.

Run `python -B check.py --tex ../sn-article.tex` to compare appendix tables to a local manuscript. From the repository root, `python -B replay.py --full --check-tex path/to/sn-article.tex` checks all eight tables, connects the 1,008 main records to the original archive, and recomputes the reduction in false alignment scores when only group frequencies change.

## Sensitivity to the reference subset and dataset choice

Run `python -B sensitivity.py` to verify all rows of expected/sensitivity.csv. The code first takes mean absolute errors across reports within each reference, then averages references within each dataset. For each subset it either keeps all seven datasets or excludes one dataset in turn. Positive reductions favor CoRD. Each percentage uses the mean baseline MAE of the retained datasets as its denominator.

References 1–3 informed the corrections and 1–4 informed classifier descriptor selection. References 5–6 avoid both steps, although nodes can overlap with other references. Each dataset contributes 16 graph pairs to this last comparison. The analysis is post hoc. For C against direct counting, Last.fm accounts for 96.98% of the net reduction on these references. The numerator is the difference in MAE on Last.fm and the denominator is the sum of the seven paired differences. The overall reduction changes from 8.11% to 0.31% when Last.fm is omitted.

## Files

* hist/ contains exact canonical type counts for the original 42 reference graphs and 336 generated graphs. samples/ contains independent sampler counts for the 42 references plus empirical paired counts for the timing subset. Type keys encode five node types and ten potential edges, with zero for an absent edge.
* observations/main.csv contains the 1,008 original generated-graph records used for subset comparisons, including the joint correction columns from the frequency archive. Each reference contributes 24 reports. The paired resampling seed is 4109690. The simulated type draws for Appendix A use 20261219.
* medium/ contains 40 exact type histograms, 200 sample histograms and 40 higher-budget validation histograms. observations/screen.csv lists the computational screen including excluded sizes. The screen used degrees before scoring. No exclusion was made by estimation error. The 20 pairs use overlapping vertex subsets and do not constitute 20 independent generators.
* observations/ stores run-level timings, acceptance rates and the cost protocol. expected/ stores the summary files against which the replay is checked. In paired_diagnostics.csv the ref number starts the inclusive range ending at 6. Positive diff means lower error for CoRD. The flat label denotes joint correction.
* methods/ contains the frozen estimator, five-node census, sampler and timing drivers. These are source files for the original measurements. The offline checker uses saved observations and requires neither licensed weights nor raw graphs.

## Optional new measurements

Build the C++17 executables in a separate working copy of methods/. The graph files must be supplied by the researcher. The first line gives the vertex and edge counts, the second the integer node types and each subsequent line a zero-based pair of endpoints and a positive edge type. Each undirected edge is listed once. Use filenames BANK-ref.txt and BANK-bcm.txt with the seven labels used in observations/screen.csv.

~~~sh
g++ -std=c++17 -O3 census5.cpp -o census5
g++ -std=c++17 -O3 access_sparse.cpp -o access
python -B medium.py /path/to/graph-folder
python -B stress.py
~~~

The medium-size experiment needs the original reference and BCM graph pairs to regenerate subgraphs. The extended counter is for five nodes on input graphs up to 5,056 vertices. The sampler accepts a graph file, seed and draw count in simple mode. Times include the two access processes, their input and output streams and numerical scoring. Decoding the streams and writing the evidence files are outside timed regions. The programs run one thread per job with up to four jobs on the original shared server. Limit BLAS, MKL and OpenMP to one thread when repeating the timing. Start in a fresh directory to avoid reusing existing census files.

For classifier timing use the separate GPU environment and licensed checkpoint described in the v2.2.0 refit guide. G points to that repository, RQ to the extracted CoRD-typedPGD archive containing inputs/, features/ and probs/, and CHECKPOINT to the external file. The methods/time_pgd.py driver uses only the stored inputs for predictions, synchronizes CUDA, then compares against the frozen outputs outside the timed region. Use methods/time_cpu.py with RQ in the CPU environment for direct counting, half-count smoothing, joint correction and CoRD. Their inputs are the same paired counts aggregated across folds. Empirical timings are implementation-specific.
