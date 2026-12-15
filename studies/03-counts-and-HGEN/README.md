# RelScope post-review checks, 2026-12-14

This offline archive replays the review checks. Extract in a clean folder and run `python -B replay.py` with Python 3.9+, NumPy, pandas and SciPy. No GPU, training or web access is required. Check the original unpacked files with `sha256sum -c SHA256SUMS` before running. Replay refreshes the derived CSV summaries. Minor last-digit changes are possible across library versions.

The experimental design, empty-frame rule and later checks are documented in results/review_checks_20261213. Tables and report-level estimates are in the same folder. The script verifies the three-round estimator from the archived TenGAN-CP draws, computes its probability ablations and small-signal comparisons, checks timing against the original scores, selects budgets by median time, recomputes HGEN scores from conditional observations and held-out typed-PGD probabilities, and validates the main numbers. The original fitting data, private model binaries, weights and source networks are not required or distributed. The main manuscript uses exact validation values, fixed timing records, retained-frame estimates and PGD predictions as inputs. Replaying them does not train PGD or measure a new machine. The edge access and timing source code is included for inspection. Rerunning from edge lists also requires the original research project and its graph archives. File paths in the scripts refer to the extracted tree. This package covers the new checks, not the original six-collection construction.

## Fields

* cp, equal, self and shapes refer to observed frequencies, matched frequencies, same-network samples, and a control changing only group frequencies.
* combined is frozen RelScope. poolhalf and fd are the conditional half-count and empirical estimates. uniform, sym and rev change only the smoothing target or the side-specific shrinkage in the probability-stage sensitivity check.
* budget_pairs.csv records errors and median CPU or wall time per output. grid and grid_half are raw and half-smoothed estimates reported as MAE under the measured time budget. frame in the budget tables uses independent draws of fixed size. frame_pairs.csv uses the actual first-stage draws and stores scores. The two checks use different random streams.
* hgen/reports.csv contains scores including unavailable rows. hgen/summary.csv gives errors under method names, mean scores in columns ending in _mean, and intervals for paired MAE differences by training seed. frame and frame_half in that file use first-stage observations. Suffix _all includes the six reports excluded from the paired comparison.
* An output, report or draw is not an independent dataset. Intervals describe resampling the specified references or training seeds only.

