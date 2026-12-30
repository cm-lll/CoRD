# CoRD results for v2.7.3

Mean absolute error in millionths of a bit. **Bold** indicates the smallest observed error where marked in the manuscript. C is the within-group component and J is total local divergence. [Machine-readable rows](current.json) · [Computation](../analysis/tables.py) · [Replay instructions](../README.md)

## Table 1. Generated graph pairs

Each panel starts with the 112 pairs from references 5–6. Dataset rows and the final mean use all 336 pairs. The first four columns after Sample use held-out classifier probabilities. Orbit-KLR also uses group labels. See [classifier adaptations and paired comparisons](../experiments/).

### Within-group component C

| Sample | Orbit-KLR | GKLR-WL | Typed GIN-KLR | typed-PGD | Direct | Half | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Refs. 5–6 | 3127.2 | 2381.4 | 2773.3 | 2599.7 | 730.3 | 859.8 | **671.1** |
| ACM | 2639.8 | 2192.2 | 2631.4 | 2286.9 | 581.4 | 717.6 | **578.0** |
| DBLP | 1044.1 | 941.6 | 1074.0 | 1025.8 | 359.8 | 353.0 | **348.5** |
| Hetionet | 6219.3 | 4978.6 | 5477.6 | 5223.7 | 1068.8 | 1186.2 | **925.7** |
| IMDB | 1513.7 | 1462.7 | 1787.1 | 1474.1 | **424.2** | 472.7 | 425.5 |
| Last.fm | 6425.5 | 5050.7 | 5449.1 | 5297.3 | 1012.9 | 1282.0 | **644.4** |
| MovieLens | 1012.3 | 949.6 | 1057.5 | 991.9 | **269.4** | 272.5 | 273.1 |
| PubMed | 12498.2 | 8461.4 | 10541.0 | 12316.9 | 2295.8 | 3035.3 | **1181.9** |
| All refs. | 4479.0 | 3433.8 | 4002.5 | 4088.1 | 858.9 | 1045.6 | **625.3** |

### Total local divergence J

| Sample | Orbit-KLR | GKLR-WL | Typed GIN-KLR | typed-PGD | Direct | Half | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Refs. 5–6 | 8916.8 | 7835.5 | 8712.1 | 4354.4 | 2544.7 | 2376.6 | **2164.2** |
| ACM | 7379.2 | 6725.5 | 7718.1 | 4665.1 | 2161.7 | 2061.9 | **2043.9** |
| DBLP | 3480.5 | 3662.0 | 4058.9 | 2689.8 | 2080.7 | 2063.4 | **1983.3** |
| Hetionet | 13874.7 | 11142.8 | 13318.1 | 5392.9 | 3909.0 | 3272.7 | **2213.0** |
| IMDB | 6525.9 | 6690.1 | 6724.1 | 3288.0 | 2118.6 | 2076.7 | **2051.6** |
| Last.fm | 15465.0 | 11881.8 | 12417.6 | 6911.4 | 4243.6 | 3463.9 | **2407.3** |
| MovieLens | 2561.9 | 2592.5 | 2921.7 | 2311.0 | 1768.3 | 1762.7 | **1728.3** |
| PubMed | 34846.3 | 24369.5 | 31174.5 | 27415.0 | 9829.6 | 6841.6 | **2570.2** |
| All refs. | 12019.1 | 9580.6 | 11190.4 | 7524.7 | 3730.2 | 3077.6 | **2142.5** |

## Table 2. Controlled changes

The same-graph comparison uses 126 trials. Each other control uses 1,008 trials.

### Errors by target

| Control | Target | PGD | Direct | Half | Adaptive | Joint | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same graph | C | **0.0** | 1005.1 | 620.1 | 632.6 | 32.6 | 53.8 |
|  | J | **3.6** | 4417.0 | 4031.9 | 4044.4 | 115.6 | 151.4 |
| Across groups only | C | **0.0** | 778.6 | 543.6 | 548.7 | 126.2 | 47.5 |
| Within groups only | C | 4514.7 | 1047.7 | 1386.4 | 1059.8 | 805.6 | **797.5** |
|  | J | 4125.7 | 3090.2 | 2140.5 | 2310.7 | 835.1 | **815.3** |
| Weak within-group shift | C | 1305.1 | 920.9 | 548.5 | 587.0 | 298.3 | **285.1** |
|  | J | 1236.7 | 3237.9 | 2816.4 | 2872.9 | 342.0 | **331.5** |

## Figure 3. Sensitivity to structural changes

[Figure A2](../figure_a2/) compares the Table 2 methods on these trials and gives the absolute errors at each permutation rate.

[Paired accuracy and reference resampling ranges](../figure3/) cover five permutation rates versus zero and strong versus weak changes at matched group frequencies.

## Figure 4. Separate and adaptive corrections

[Reproduce both panels](../figure4/). The two CSV files preserve the unrounded errors and the percentage reductions shown in the chart.

## Table A1. Seven generator settings

Counts in parentheses give the number of eligible outputs. The HGEN row gives equal weight to IMDB and PubMed, averaging over fits within each dataset. The other rows cover all seven datasets.

### Within-group component C

| Generator | Direct | Half | Adaptive | Joint | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: |
| BCM (84) | 1016.98 | 519.11 | 526.96 | 385.15 | **372.22** |
| TenGAN-CP (84) | 811.92 | 1202.23 | 1015.16 | **668.07** | 703.99 |
| TenGAN-R (84) | **793.75** | 1620.81 | 1284.97 | 800.86 | 833.23 |
| VGAE (84) | 812.93 | 840.37 | 710.24 | 596.80 | **591.76** |
| GAE (84) | 1029.40 | 612.55 | 626.78 | **102.81** | 114.23 |
| Thresholded CP (167) | 1178.08 | 758.19 | 748.38 | 631.13 | **608.07** |
| HGEN (50) | 5558.37 | 1599.16 | 2392.97 | **1194.05** | 1397.03 |

### Total local divergence J

| Generator | Direct | Half | Adaptive | Joint | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: |
| BCM (84) | 4352.55 | 3709.49 | 3783.84 | 1319.87 | **1305.31** |
| TenGAN-CP (84) | 3965.81 | 3183.04 | 3231.27 | 2616.15 | **2573.89** |
| TenGAN-R (84) | 3240.43 | 2656.04 | 2763.17 | 2522.00 | **2506.82** |
| VGAE (84) | 3362.00 | 2761.71 | 2757.67 | 2195.70 | **2183.98** |
| GAE (84) | 4481.67 | 4056.52 | 4072.04 | **317.73** | 321.67 |
| Thresholded CP (167) | 5157.03 | 4117.09 | 4071.53 | 2786.61 | **2753.69** |
| HGEN (50) | 18632.12 | 14607.75 | 15467.63 | **3321.19** | 3568.20 |

## Table A2. Nested samples

Entries give errors on generated graph pairs and in the across-groups-only control. R0 subtracts the full conditional chance term. [Unrounded comparison](joint_budgets.csv) · [Figure A1 data in bits](budget.csv)

### All references

| Draws | Joint C | R0 C | CoRD C | Joint J | CoRD J | Groups Joint C | Groups R0 C | Groups CoRD C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 | 11348.70 | 10935.97 | 10304.16 | 50010.83 | 48059.50 | 3122.42 | 2693.44 | 3513.39 |
| 1,536 | 2908.54 | 3447.51 | 2862.47 | 9128.62 | 9163.63 | 746.63 | 430.65 | 524.87 |
| 6,144 | 1294.82 | 1598.00 | 1305.91 | 4552.90 | 4506.73 | 354.17 | 143.16 | 169.75 |
| 24,576 | 612.72 | 739.22 | 625.30 | 2163.43 | 2142.50 | 126.21 | 41.82 | 47.52 |

### References 5–6

| Draws | Joint C | R0 C | CoRD C | Joint J | CoRD J | Groups Joint C | Groups R0 C | Groups CoRD C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 | 10247.39 | 10111.67 | 9583.35 | 37308.55 | 36307.59 | 3278.29 | 2681.45 | 3342.68 |
| 1,536 | 2786.75 | 3080.89 | 2789.14 | 8391.07 | 8461.00 | 671.68 | 332.36 | 395.30 |
| 6,144 | 1334.85 | 1425.30 | 1324.85 | 4263.79 | 4268.46 | 196.27 | 93.33 | 105.98 |
| 24,576 | 672.52 | 696.75 | 671.06 | 2170.12 | 2164.16 | 61.53 | 29.40 | 31.86 |

## Older exports

The [historical fragments](historical/) are retained for the frozen input checks. They use earlier table numbers. Other CSV files in this directory contain intermediate or supplementary summaries.
