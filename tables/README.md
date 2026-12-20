# CoRD results for v2.5.0

Mean absolute error in millionths of a bit. **Bold** indicates the smallest observed error where marked in the manuscript. C is the node-sharing contribution and J is total local divergence. [Machine-readable rows](current.json) · [Computation](../analysis/tables.py) · [Replay instructions](../README.md)

## Table 1. Generated graph pairs

Each panel starts with the 112 pairs from references 5–6. The seven dataset rows and the final mean include all 336 pairs. PGD denotes the adapted typed-PGD baseline.

### Alignment contribution C

| Dataset | PGD | Direct | Half | Adaptive | Joint | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Refs. 5–6 | 2599.7 | 730.3 | 859.8 | 755.3 | 672.5 | **671.1** |
| ACM | 2286.9 | 581.4 | 717.6 | 636.0 | **574.2** | 578.0 |
| DBLP | 1025.8 | 359.8 | 353.0 | 351.7 | 351.2 | **348.5** |
| Hetionet | 5223.7 | 1068.8 | 1186.2 | 1061.1 | **925.6** | 925.7 |
| IMDB | 1474.1 | **424.2** | 472.7 | 438.0 | 425.4 | 425.5 |
| Last.fm | 5297.3 | 1012.9 | 1282.0 | 1034.3 | **640.7** | 644.4 |
| MovieLens | 991.9 | 269.4 | 272.5 | **268.7** | 274.1 | 273.1 |
| PubMed | 12316.9 | 2295.8 | 3035.3 | 2400.5 | **1097.7** | 1181.9 |
| All refs. | 4088.1 | 858.9 | 1045.6 | 884.3 | **612.7** | 625.3 |

### Total divergence J

| Dataset | PGD | Direct | Half | Adaptive | Joint | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Refs. 5–6 | 4354.4 | 2544.7 | 2376.6 | 2386.5 | 2170.1 | **2164.2** |
| ACM | 4665.1 | 2161.7 | 2061.9 | 2085.0 | **2040.2** | 2043.9 |
| DBLP | 2689.8 | 2080.7 | 2063.4 | 2063.3 | 1984.6 | **1983.3** |
| Hetionet | 5392.9 | 3909.0 | 3272.7 | 3380.6 | 2229.4 | **2213.0** |
| IMDB | 3288.0 | 2118.6 | 2076.7 | 2088.5 | 2054.4 | **2051.6** |
| Last.fm | 6911.4 | 4243.6 | 3463.9 | 3511.7 | 2425.7 | **2407.3** |
| MovieLens | 2311.0 | 1768.3 | 1762.7 | 1763.3 | 1728.7 | **1728.3** |
| PubMed | 27415.0 | 9829.6 | 6841.6 | 7045.5 | 2681.1 | **2570.2** |
| All refs. | 7524.7 | 3730.2 | 3077.6 | 3134.0 | 2163.4 | **2142.5** |

## Table 2. Controlled changes

The same-graph comparison uses 126 trials. Each other control uses 1,008 trials.

### Errors by target

| Control | PGD | Direct | Half | Adaptive | Joint | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same graph C | **0.0** | 1005.1 | 620.1 | 632.6 | 32.6 | 53.8 |
| Same graph J | **3.6** | 4417.0 | 4031.9 | 4044.4 | 115.6 | 151.4 |
| Groups only C | **0.0** | 778.6 | 543.6 | 548.7 | 126.2 | 47.5 |
| Alignments only C | 4514.7 | 1047.7 | 1386.4 | 1059.8 | 805.6 | **797.5** |
| Alignments only J | 4125.7 | 3090.2 | 2140.5 | 2310.7 | 835.1 | **815.3** |
| Weak alignment changes C | 1305.1 | 920.9 | 548.5 | 587.0 | 298.3 | **285.1** |
| Weak alignment changes J | 1236.7 | 3237.9 | 2816.4 | 2872.9 | 342.0 | **331.5** |

## Table 3. Effects of separate and adaptive corrections

Panel (a) marks the smallest error per column. Panel (b) keeps the estimate of B fixed and marks the smallest error per row.

### (a) Separate corrections

| Correct B | Correct C | Original C | Original J | Fresh C | Fresh J |
| --- | ---: | ---: | ---: | ---: | ---: |
| No | No | 858.90 | 3730.19 | 857.69 | 3794.86 |
| No | Yes | **625.30** | 3282.75 | **601.61** | 3329.27 |
| Yes | No | 858.90 | 2355.59 | 857.69 | 2324.06 |
| Yes | Yes | **625.30** | **2142.50** | **601.61** | **2110.00** |

### (b) Adaptive correction for C

| Setting | R0 only | R1 only | CoRD |
| --- | ---: | ---: | ---: |
| Generated graphs | 739.22 | 649.08 | **625.30** |
| References 5–6 | 696.75 | 676.51 | **671.06** |
| Fresh samples | 698.03 | 625.16 | **601.61** |
| Same graph | **46.24** | 314.95 | 53.76 |
| Groups only | **41.82** | 190.85 | 47.52 |
| Alignments only | 949.52 | 826.95 | **797.50** |
| Weak alignment changes | **270.52** | 384.81 | 285.08 |

## Table A1. Seven generator settings

Counts in parentheses give the number of eligible outputs. The HGEN row gives equal weight to IMDB and PubMed, averaging over fits within each dataset. The other rows cover all seven datasets.

### Alignment contribution C

| Generator | Direct | Half | Adaptive | Joint | CoRD |
| --- | ---: | ---: | ---: | ---: | ---: |
| BCM (84) | 1016.98 | 519.11 | 526.96 | 385.15 | **372.22** |
| TenGAN-CP (84) | 811.92 | 1202.23 | 1015.16 | **668.07** | 703.99 |
| TenGAN-R (84) | **793.75** | 1620.81 | 1284.97 | 800.86 | 833.23 |
| VGAE (84) | 812.93 | 840.37 | 710.24 | 596.80 | **591.76** |
| GAE (84) | 1029.40 | 612.55 | 626.78 | **102.81** | 114.23 |
| Thresholded CP (167) | 1178.08 | 758.19 | 748.38 | 631.13 | **608.07** |
| HGEN (50) | 5558.37 | 1599.16 | 2392.97 | **1194.05** | 1397.03 |

### Total divergence J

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

Entries give errors on generated graph pairs and in the groups-only control. R0 subtracts the full conditional chance term. [Unrounded comparison](joint_budgets.csv) · [Figure A1 data in bits](budget.csv)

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

The [historical fragments](historical/) are retained for the frozen input checks. They predate the five-table layout. Other CSV files in this directory contain intermediate or supplementary summaries.
