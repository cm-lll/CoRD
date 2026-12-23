> **Historical archive.** The table numbers, dependencies and standalone commands below describe the original inputs. Use the [current replay instructions](../README.md) for v2.6.0 and the current manuscript. The film example in the current paper is verified by [check_figure1.py](../check_figure1.py).

# CoRD | Review package | v2.1.2

This package rebuilds comparisons for the manuscript on one reference graph and one generated graph. It contains derived counts, predictions, metadata and CPU measurements. It does not include the authors' manuscript, raw edge lists, licensed model weights or trained generators. The two original archives under frozen/archives are unchanged. Some historical notes inside these archives describe earlier protocol decisions. Use the English guide here and the frozen implementation for the current paper.

## Quick check

Use Python 3.9 with the versions in frozen/method/requirements.txt. Run these commands in the extracted folder, with assertions enabled.

```sh
sha256sum -c MANIFEST.sha256
python -B sanity.py
python -B manuscript_tables.py
python -B timing/check_csv.py
```

The first command verifies the source data and scripts as distributed, prior to rebuilding tables. The second checks the Figure 1 example, support, bounds, label exchange, the 65/66 switch, mismatched budgets and extreme sample sizes. The third checks both original archive digests. It reads saved scores from the two archives, aligns 4,158 reports by their full identities, checks their shared quantities and rebuilds numerical rows for Tables 1–4 in tables/, as well as reference characteristics and generator summaries. The last command independently aggregates timing observations for Section 4.6. It can also run inside timing/. No network or GPU is needed for any of these checks.

## Replay from counts and predictions

For a deeper check, extract each original archive separately and run the following commands from this directory. The replay scripts verify checksums and compare recomputed outputs with the archived files. Their own README files provide further details in Chinese.

```sh
python -m zipfile -e frozen/archives/CoRD-frequency-replay.zip replay
python -m zipfile -e frozen/archives/CoRD-typedPGD-same-draws.zip replay
python -B frequency.py replay/CoRD-frequency-replay
python -B replay/CoRD-typedPGD/replay.py
```

The frequency replay recomputes estimates and numerical checks from saved frequency tables. It includes a historical protocol audit with an optional --full mode. The classifier replay recomputes scores from held-out probabilities. Neither replay trains a model. For independent refitting from the archived descriptors, see [refit/README.md](https://github.com/cm-lll/CoRD/tree/v2.1.2/refit). It supersedes the instructions inside the frozen classifier archive. The optional fit requires a separate CUDA environment and a legally obtained TabPFN v2.5 checkpoint. Use this release for new fits. It restores the original numerical library load order. The independent table check compares the refitted results with all 23 typed-PGD entries in Tables 1 and 2. The timing checker verifies reported summaries, without re-running sampling from edge lists. Reference graph construction, new generator training and exact graph censuses require data beyond this package.

The portable wrapper `frequency.py` invokes the frozen numerical code and preserves the original per-score checks. The historical zero diagnostic counts values exactly equal to zero. A different numerical library can return a tiny positive value instead. If counts differ, the wrapper recomputes both integer counts from their respective report rows. It prints the discrepancy and fails unless every changed indicator involves values within 16 machine epsilons of zero in float64. This check never rounds or changes scores, table entries or archived files.

## Figure 1 example

Run `python -B compare.py --demo` from this extracted folder with g++ and C++17. The exact counts appear under `figure1_exact`. Among 1,000 subgraphs on each side, the highlighted patterns occur 100 and 300 times. The shared-node pattern occurs 75 times in each graph. Its share among the highlighted patterns changes from 75% to 25%. The example divides the other subgraphs equally between the two remaining drawings. The estimated B, C and J use a separate sample of 24,576 draws per side. The sampler draws with replacement.

## Evidence map for the 21-page manuscript

See PROTOCOL.md for the generation settings and classifier implementation details. The frozen inputs and numerical routines are unchanged.

- The reference summary in tables/data.tex combines reference_stats.csv (counts only for the 42 reference graphs) and graph-pair targets. The per-generator breakdown is in tables/generator.csv and tables/byfamily.tex. These two detailed summaries accompany Sections 4.1 and 4.2. For a complete pair, B is divergence of group probabilities, J is joint divergence, C is their difference and M is the separate matched diagnostic. Local structures are connected induced five-node subgraphs with at least two edge types.
- Tables 1 and 2 use tables/combined.csv, tables/by_bank.csv and tables/by_setting.csv. The manuscript rows are tables/bydata.tex and tables/controls.tex. In each numbered table, pgd, direct, half and new refer to typed-PGD, direct counting, half-count smoothing and CoRD where applicable. The flat column in the supporting CSV files is the joint correction discussed in Section 4.4. Main settings bcm, cp, rescal and vae refer to BCM, TenGAN-CP with matched edge counts, TenGAN-R and typed VGAE. The rows called real are comparisons with natural generator outputs. The other rows are same graph, group frequencies only, alignment only and weaker alignment change. Rows for controls with zero truth give mean nonnegative estimates. The groups-only target is C. It need not have J equal to zero.
- Table 3 (tables/ablation.tex) uses the four combinations of group and alignment estimators in expected/overall.csv from the frequency archive. For the original (archive) and new (fresh) samples the two targets appear side by side. C uses adaptive or new. The four J rows use adaptive, keepB, sameB_adaptive and new, respectively. Its archived adaptive smoother is src/model.py, function estimate. It uses the reference placement distribution u, estimated variances and unequal sample sizes. For a group with a single observation on one side, the primary variance fallback there is u times (1−u). This method enumerates feasible alignments. CoRD does not.
- Table 4 (tables/extra.tex) is aggregated separately over auxiliary outputs. Rows are direct, half, adaptive, flat (Joint) and new (CoRD). Columns give C and J for GAE (84), thresholded CP (167) and HGEN (50). The HGEN means give the two datasets equal weight, averaging within fits before pooling.
- Section 4.6 uses timing/*.csv. Read timing/README.md for scope and conditions. Higher-budget results are estimates.
- Figure 3 uses tables/budget.csv. There are no additional conditional samples at any point on this curve.
- The classifier archive includes per-report scores, historical descriptor choices and the seven complete checks of default row fingerprints. The production comparison disabled row fingerprints. See expected/summary.csv, by_cell.csv and native_triples.csv. The reported intervals are descriptive paired resamples of reference graphs within each dataset.

## Implementation detail for reproducibility

The archive's historical short description of the zero case needs clarification. In the released function combine, the denominator is max(raw, 1e−30). The function applies the same correction even if the empirical score is zero. For a single category with two identical observations per side, the estimated J is about 0.18097 bit. At the main budget of 24,576 per graph the same example gives zero. The estimator was not modified when preparing the manuscript. The bound involving matched mass applies to the underlying distributions. It is not an extra projection of the estimates.

The frozen method accepts equal positive total counts. The function estimate takes dictionaries of canonical typed subgraph keys and positive multiplicities. The example in figure1.py illustrates the order of the node types and edge positions. Only the code of an observed structure is required. No graph-level truth enters the estimator.
