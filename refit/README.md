# Refit typed-PGD from the archived inputs

Use this optional workflow for the typed-PGD comparison in Tables 1 and 2. The main CPU replay already checks the reported numbers from the saved predictions. This workflow refits the source classifier on precomputed descriptors. It uses the archived splits and feature selection. It does not require the original research project, a generator, raw graphs or an account on a compute service.

The CPU replay checks the same 25 published typed-PGD cells using archived scores. To run that check alone, use `python -B refit/check_tables.py --archive-only`. Version 2.7.1 updates the column selection for the seven-method Table 1. This check does not fit a classifier or replace the optional GPU procedure below.

## Environment

Use a separate Python 3.9 environment on Linux with an NVIDIA GPU. The reference configuration used PyTorch 2.5.1 with CUDA 12.1, TabPFN 6.3.2, four ensemble members, FP32 inference, random state 0 and temperature 0.9. Keep the CPU replay environment separate because the NumPy, pandas and SciPy versions differ. The attention code depends on the specified TabPFN version.

Run these commands from the repository root or the extracted review ZIP. Run the fit as a standalone process. It loads scikit-learn before PyTorch, matching the original experiment. Importing PyTorch earlier in a notebook can change predictions even with identical version numbers.

```sh
python3.9 -m venv ../cord-refit-env
. ../cord-refit-env/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r refit/requirements.txt
python -m pip check
```

Obtain `tabpfn-v2.5-classifier-v2.5_default.ckpt` separately from [Prior Labs](https://huggingface.co/Prior-Labs/tabpfn_2_5) under the provider's terms. Place the file outside the repository and set `CHECKPOINT` to its local path. The runner checks SHA-256 `5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12` before inference. It disables telemetry and Hub downloads. Never commit a checkpoint, access token, virtual environment or private dataset.

## Run

```sh
export CHECKPOINT=../tabpfn-v2.5-classifier-v2.5_default.ckpt
python -B refit/prepare.py ../cord-fit
python -B refit/run.py ../cord-fit --checkpoint "$CHECKPOINT" --banks ACM --reports 0
python -B refit/verify.py ../cord-fit --banks ACM --reports 0
```

Preparation verifies the classifier archive digest and copies only fourteen numeric files into a new directory. The fit reads the selected descriptor matrix, count histograms and fold indices. It never reads archived predictions, target divergences or CoRD scores. Verification reads the archived probabilities and recomputes group, alignment and total scores after fitting.

To repeat the complete comparison, allow time for 4,158 reports with three fits each. Each fold trains on 16,384 examples per source and evaluates the remaining 8,192 per source. The runner retains multiplicities of repeated feature rows. The PubMed jobs also combine identical descriptor rows with equal labels. Run these commands after the example.

```sh
python -B refit/run.py ../cord-fit --checkpoint "$CHECKPOINT" --resume
python -B refit/verify.py ../cord-fit
python -B refit/check_tables.py ../cord-fit
```

For multiple GPUs run separate processes with distinct `CUDA_VISIBLE_DEVICES` values. Give each process a different `--shard i` and the same `--shards n`, for i from 0 to n−1. Use the same bank list in every process and run verification once all shards finish. Use `--resume` only with results from the same inputs and configuration. It skips existing files. To start over, prepare a new directory.

Verification requires every requested file and checks the held-out masks. The output CSV for each dataset includes the three scores, their absolute differences from the archived scores and the largest probability difference. Each invocation writes the requested subset to `verified-<dataset>.csv`. Use the default full verification last. The default absolute tolerance of 0.0001 is a numerical diagnostic for floating-point differences. It is independent of the manuscript's error measures. Inspect any mismatch before attributing it to hardware. The archived-probability replay is the check for the exact printed values.

The table check reads the seven freshly verified CSVs. It computes mean absolute errors against the archived targets and checks all 18 typed-PGD values in Table 1 (including references 5–6) and 7 in Table 2 at the displayed precision of one decimal place in millionths of a bit. It writes `typed-pgd-cells.csv` to the work directory. A match at printed precision does not guarantee exact equality of individual probabilities. For a stricter comparison, use `python -B refit/verify.py ../cord-fit --atol 1e-10`.

Version 2.1.1 imported PyTorch before scikit-learn. In an independent check on PubMed, this changed an individual held-out probability by 0.00012147. Version 2.1.2 restores the original order and retains the original verification tolerances. Use a fresh work directory when switching versions.

## Optional attention checks

```sh
python -B refit/run.py ../cord-fit --checkpoint "$CHECKPOINT" --audit
python -B refit/verify.py ../cord-fit --audit
```

The first audit compares native, dense and compressed predictions on the first fold of five reports per dataset, using 512 training draws per source. The second uses the default fingerprint feature and standard attention on all three full folds of report 216 for each dataset. These checks are separate from the main compressed run. Standard attention can take substantially longer.

The historical source snapshots and Chinese instructions inside the two frozen input archives describe the original development environment. This directory supersedes the historical refitting commands. Rebuilding descriptors from raw graphs, choosing descriptors again, fitting generators and enumerating exact targets are outside the scope of the archived-input workflow.
