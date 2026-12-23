# Figure 3. Ablation study

Run from the repository root in the [replay environment](../README.md). The output directory must be new.

~~~sh
python -B -m analysis.figure3 --out outputs/data
~~~

For the PDF and editable SVG, install the optional plotting dependencies first. The renderer uses Liberation Sans with DejaVu Sans as a fallback. Font choice or backend versions may change the layout slightly.

~~~sh
python -m pip install -r figure3/requirements.txt
python -B -m analysis.figure3 --out outputs/plot --plot
~~~

[Numeric checks](../analysis/figure3.py) use unrounded trial results. Both CSV files give MAEs in millionths of a bit. Columns ending in **reduction_pct** give percentages. Each reduction is 100 times (baseline MAE minus method MAE) divided by baseline MAE. Round only for the plot. Positive values mean lower error for the method, negative values mean higher error and zero means equal error.

## (a) Correcting across and within groups

[separate.csv](separate.csv) contains 16 errors. Each of the four combinations of corrections is tested for both the within-group component C and total divergence J, on both original and fresh draws. Each sample series covers the same 336 graph pairs with three trials per pair. The row **Neither** gives the direct-counting baselines. For each target and sample series the plot shows the remaining three rows, for a total of 12 bars.

## (b) Adaptive weighting

[adaptive.csv](adaptive.csv) contains 21 errors. The estimate of B stays fixed. Each line connects two comparisons for the same setting. The blue circle uses full subtraction (R0 only) as the baseline. The orange diamond uses R1 only, which reduces the correction for patterns observed on just one side. Both points compare CoRD with their respective baselines.

On generated graphs both points favor CoRD (+15.4% and +3.7%). For two samples from the same graph the blue circle lies left of zero (−16.3%) and the orange diamond lies right (+82.9%). The line pairs comparisons within one row. It does not represent an uncertainty interval.

The [renderer](../analysis/plot_figure3.py) uses the recomputed data directly. All four [tables](../tables/) and the data for Figure 3 are checked by the top-level replay.
