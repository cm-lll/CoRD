# Controlled graph distributions

Use the root replay command. The local entry point checks 248 batches and selects the 60 cross-relation batches with known divergence between 0.14 and 0.16 bits. Each source contributes 48 fitting and 48 test graphs per batch. Test conditions were held out. Results are averaged within a collection and then across collections.

- `batches.csv` identifies each trial, the known JS and the original scores. The six values of `bank` are observed (Hetionet), movielens, dblp, lastfm, route_new (PathGame) and word_new (COCO word ordering).
- `probabilities.npz` contains numerical arrays in the same trial order. Load with `allow_pickle=False`. The `single` and `sigmoid` arrays contain the structural and PGD test probabilities before and after repeated sampling. Each test row places the 48 real graphs before the 48 generated graphs.
- `hits` contains the counts of matches in 128 draws from each source for the fitting and test queries. `component` contains the four input probability streams for recomputing the two fitted combinations. The two partitions are out-of-fold fitting and test predictions. The split and label arrays are in `core/splits.py`.
- `replay.py` recalculates the held-out log scores, refits the combinations from the archived counts and component probabilities, and checks the predictions with absolute tolerance 2e-7. It uses the original full-precision score columns for the final average to avoid rounding differences from stored prediction precision.

This diagnostic uses a different target from the local five-node studies. The numerical archive supports prediction-level checks without distributing the original graphs, player histories, captions or trained classifiers.
