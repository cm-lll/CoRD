# Figure A2. Ranking and estimation

These post hoc checks compare the six methods in Table 2 on the **same observations as Figure 3**. They use the archived counts and out-of-fold predictions. They do not require original graphs, new samples, GPU training or model weights.

## Draw the figure from the two published CSVs

From the repository root in a clean Python 3.9 environment, choose a new output directory.

~~~sh
python -m pip install -r figure_a2/requirements.txt
python -B -m analysis.plot_figure_a2 --out outputs/a2
~~~

The command writes SensitivityChecks.pdf, SensitivityChecks.svg and SensitivityChecks.png. The manuscript uses Liberation Sans. The source is [plot_figure_a2.py](../analysis/plot_figure_a2.py).

## Verify the data and redraw

~~~sh
sha256sum -c SHA256SUMS
python -B -m analysis.figure_a2 --out outputs/a2-verified --plot
~~~

[The verifier](../analysis/figure_a2.py) compares the reconstructed rows with both published CSVs, including the separate rows for references 5–6. It also checks the two shared methods against [the paired results in Figure 3](../figure3/paired_accuracy.csv). The calculation runs as part of the standard CPU replay. To check just these numbers without drawing, install the root requirements and run the following command.

~~~sh
python -B -m analysis.figure_a2
~~~

## Read the panels

- **(a) Paired accuracy.** For each run, compare the total score at each nonzero rate with that run's score at zero. The last column instead compares full and quarter-strength shifts at matched group frequencies. A difference within 1e-12 earns half credit. Higher percentages mean better ordering.
- **(b) and (c) Estimation.** For each trial, take the absolute difference from the exact target for total divergence J or the within-group contribution C, then average. Smaller errors mean better estimates. The 0% draws come from the permutation experiment, independently of Table 2's same-graph trials.
- [permutation.csv](permutation.csv) has 72 rows for six methods, six rates and two reference subsets. Each rate has 126 trials on all references and 42 on references 5–6. The accuracy cell at zero is empty. The CSV stores errors in bits. The plot multiplies them by 1,000,000. It displays all references.
- [matched.csv](matched.csv) has 12 rows. Each method uses 1,008 paired trials across all references and 336 on references 5–6. The cells report correct, tied and reversed comparisons and half-credit accuracy.

The [permutation inputs](../experiments/) contain the exact laws, observed fold counts and typed-PGD predictions. Direct, Half and Adaptive use the empirical group component. Joint corrects total divergence and clips the within-group residual at zero. CoRD corrects both components separately. The [frozen archive](../review/CoRD-review-replay.zip) supplies the original smoothers and the saved weak and full trial scores. These steps use the same targets and clipping rules as Table 2.
