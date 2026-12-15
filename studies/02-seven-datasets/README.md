# Seven-dataset comparison

Run the repository-level `replay.py` to perform the steps in a temporary working copy. The analysis uses six sampled reference graphs per dataset. The two thresholded TenGAN-CP cohorts contribute four generated outputs per reference in total. One output from Hetionet lacked an eligible local distribution. The analysis includes the remaining 167 pairs. Some reference graphs can overlap.

| Location | Contents |
| --- | --- |
| `reference_sizes.csv` | Type, relation and edge counts for the 42 reference graphs |
| `results/smoothing_second_20261213` and `results/smoothing_replication_20261213` | The two cohorts, target values and numerical observations |
| `research_branches/smoothing_second_20261213` | Probability model and pooling rule |
| `research_branches/pooled_comparators_20261213` | Replay stages in order — `counts.py`, `score.py`, `report.py`, `audit_results.py` |
| `results/pooled_comparators_20261213` | Protocol notes, numerical comparisons and consistency checks |

The `cp` rows use observed group frequencies. The `equal` rows compare alignments under a shared distribution of groups. The latter answer a separate question and cannot be added to the group divergence. The tables use equal dataset weights. For the main three-round comparison, `combined` denotes RelScope, `pgd` denotes typed PGD, `aug` uses additional tensor features, `wl` denotes the neighborhood kernel, `fd` uses direct counts and `poolhalf` applies half-count smoothing.

The supplied classifier predictions and tensor features allow the reported comparisons to be checked without the original third-party models. Historical protocol files describe runs in the original research environment. The reproducible entry point is the root replay script.
