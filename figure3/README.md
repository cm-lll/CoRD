# Figure 3. Sensitivity to structural changes

Run from the repository root after installing [the replay dependencies](../README.md). Choose a new output directory.

~~~sh
python -B -m analysis.figure3 --out outputs/paired
python -m pip install -r figure3/requirements.txt
python -B -m analysis.figure3 --out outputs/sensitivity --plot
~~~

The plot command produces the two CSV files, PDF, SVG and PNG. Use Liberation Sans for the manuscript appearance. The standalone command checks the [trial archive](../experiments/) against both CSVs. For score reconstruction run `python -B replay.py --full`.

- **Panel (a)** compares 10%, 30%, 50%, 70% and 100% with the zero-rate draw on the same path. Each point covers 7 datasets × 6 references × 3 replicates. One 10% comparison has exact J = 0 and is retained. Exact J decreased at least once on 86 of 126 paths. The plot tests ordering against zero, not monotonicity between adjacent rates.
- **Panel (b)** compares full and quarter-strength changes at matched group frequencies for the same graph pair and replicate. Each of the 336 pairs contributes three comparisons. This control isolates within-group changes.
- A higher score under the stronger intervention earns one point. A tie within 1e-12 earns half a point. Reversals earn zero. For CoRD and typed-PGD use total J estimates. The four other evaluators retain their own scales. The reported accuracy measures ordering and cannot establish error in bits.

[paired_accuracy.csv](paired_accuracy.csv) lists wins, ties, reversals and accuracy in percent by dataset and reference subset. The plotted rows have scope `all` and bank `All`. `PGD_signed` is an additional diagnostic without clipping. [paired_gaps.csv](paired_gaps.csv) reports CoRD minus each method in percentage points and the middle 95% of 20,000 shared reference resamples within datasets (seed 25122026). Each resampled reference retains all its comparisons. [Calculations](../analysis/figure3.py) · [Renderer](../analysis/plot_figure3.py) · [Ablation study](../figure4/)
