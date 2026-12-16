# CoRD: Measuring cross-relation discrepancy in generated heterogeneous graphs

**Research materials v1.2.0**

Cross-Relation Discrepancy (CoRD) compares one generated heterogeneous graph with one real graph. For example, a generator may reproduce the number of directing and acting edges yet assign directors and actors to the same film too often. CoRD separates changes in the frequencies of local groups from changes in how the layers share nodes within each group.

This repository includes an evaluator for typed graphs, two synthetic examples, derived experimental data and an offline replay of the eight paper tables. See [Reproducibility](REPRODUCIBILITY.md) for the data, analysis steps and limits of the replay.

Version 1.2.0 uses the name CoRD throughout the evaluation materials. The estimators, samples and numerical results are unchanged from v1.1.0. The archived study plans retain the original working name and checksums. The earlier six-collection analysis is available under the v1.0.0 tag.

## Run the paper checks

Use Linux and a fresh Python environment. The tested environment uses CPython 3.9.23. From the repository root run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B replay.py --check-only
python -B replay.py --workers 2
```

After installation the replay runs on CPU without downloads. It verifies the checksums, processes the studies in a temporary directory and writes `outputs/table_1.csv` through `outputs/table_8.csv`, the post hoc totals and logs. A successful run ends with

```text
PASS: 434 cells across Tables 1–8 at the precision shown in the paper.
```

For a fast check run `python -B replay.py --quick`. This uses the saved summaries for studies 02–05. For a separate destination add `--out path/to/directory`. Use a new directory for runs you want to keep. Leave Python assertions enabled.

## Compare two graphs

The graph examples additionally require GNU g++ with C++17 support. The sampler is compiled in a temporary directory. The first command uses a minimal pair with an exact reference value. The second creates two connected 192-node graphs.

```bash
python -B compare.py studies/04-new-generators/toys/real.txt studies/04-new-generators/toys/generated.txt
python -B compare.py --demo
```

Each toy graph has two films in the same genre, one director and one actor. Only the endpoint of the acting edge changes. All five nodes form the only eligible set. In the `retained_direct` result, the difference between group frequencies is **B = 0** and the difference within groups is **C = 1 bit**. Thus **J = 1 bit**. The finite-sample probability model can give a slightly smaller value.

For your own data run `python -B compare.py reference.txt generated.txt --seed 0`. Use the same integer meanings for node types and relations in the two files. Node IDs are local to each graph.

```text
5 4
0 0 1 2 3
0 2 1
1 2 1
0 3 2
0 4 3
```

- Line 1 gives the number of nodes and undirected edges. Line 2 gives one node type (0–15) for each node in order.
- Subsequent lines contain two zero-based node IDs and one relation ID (1–30). Use a simple graph with no loops or repeated node pairs. Include at least two relations and a connected induced five-node set containing multiple relations.
- The JSON output distinguishes the estimates obtained by keeping the initial observations from those using limited conditional samples. Check the reported status and overlap before interpreting a conditional score. The [interpretation guide](REPRODUCIBILITY.md#what-the-scores-measure) defines each target.

## Scope and reuse

The main experiment measures a distribution of local structures inside each of two fixed graphs. It does not infer the distribution of entire graphs from a single observed graph.

The release provides derived counts, numerical targets, predictions and evaluation code. It excludes original graph records, raw user content, trained model weights and third-party software distributions. See [study inputs and dependencies](REPRODUCIBILITY.md#study-inputs-and-dependencies) for details. Upstream datasets, software and weights remain subject to their providers' terms. No additional rights to those materials are granted here.
