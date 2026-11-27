# Fig-means

**Federated *k*-means with individual and group fairness for horizontally partitioned data**

This repository contains the source code, the experiment scripts, and the measured results of the paper
*"Fig-means: Federated k-Means with Individual and Group Fairness for Horizontally Partitioned Data"*
(manuscript under review).

## Contents

- [What Fig-means does](#what-fig-means-does)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Full reproduction](#full-reproduction)
- [Compared algorithms](#compared-algorithms)
- [Result files](#result-files)
- [Parameters and names](#parameters-and-names)
- [Notes on this release](#notes-on-this-release)
- [Citation](#citation)

## What Fig-means does

Traditional *k*-means groups data points, such as bank customers, by minimizing the sum of squared errors (SSE).
It faces two problems. First, it may be unfair: one protected group (for example, one gender) can dominate a
cluster, and some data points can stay far from the centroid of their cluster. Second, the data are often
distributed over clients, such as several banks, that cannot share them.

Fig-means is a **f**ederated, **i**ndividual- and **g**roup-fair *k*-**means**:

- **Group fairness.** A group regularization term in the loss penalizes clusters in which the proportion of a
  protected group leaves its allowed bounds. In every round, Fig-means repeatedly makes the move of one data point
  that lowers the loss the most.
- **Individual fairness.** Distant data points get larger weights, which pulls the centroids toward them.
- **Horizontal federated learning (HFL).** Every client holds whole data points. The clients process their data in
  parallel and upload only intermediate results (short lists of candidate moves and per-cluster sums), never raw
  data; the server approves the moves with the exact global counts. The communication of a round does not grow with
  the number of data points.

On four real-world datasets, Fig-means improves both kinds of fairness at an SSE 10.9% higher than that of
*k*-means on average, and it needs on average 81 times fewer communication rounds than an existing federated fair
algorithm.

## Repository layout

```
README.md
requirements.txt          Python packages
figmeans/                 the algorithms
  core.py                 Fig-means: loss, reassignment step, centroid shift step, simulated HFL
  data.py                 loading, subsampling, split over the clients, bounds on the group proportions
  metrics.py              SSE, largest proportion gap, largest distances
  registry.py             name -> function and default parameters of every algorithm
  baselines/              the eight compared algorithms (see "Compared algorithms")
experiments/
  run.py                  every experiment of the paper as one command
  config.py, common.py    shared settings and the function that runs one algorithm once
  grid_tau.json           second validation grid of Fig-means (see "Running")
  merge.py                merges the result files of the jobs
  stats.py                computes the numbers quoted in the text of the paper
plots/
  paper_figs.py           draws the figures of the experiments
scripts/
  download_data.py        downloads the public datasets
  prepare_data.py         raw files -> data/processed/<name>.npz
tests/
  test_figmeans.py        correctness checks on synthetic data
results_paper/            measured results used in the paper (see "Result files")
```

The core is `figmeans/core.py`. `fit` runs Fig-means either on one server (`mode="central"`, Algorithm 1 of the
paper) or in the simulated HFL (`mode="parallel"`, Algorithms 2 and 3). `build_buckets` sorts the candidate moves,
`greedy_moves` applies the moves that lower the loss the most (on the server in HFL), and `_refine` shifts the
centroids.

## Quick start

Python 3.10 or later is needed. The commands below run on Linux, macOS, and Windows.

```bash
pip install -r requirements.txt
python tests/test_figmeans.py
```

The five checks take a few seconds (numba compiles the kernels at the first call). They verify that the change
of the loss predicted for a move equals the true change, that the loss never increases over the rounds, and that
the simulated HFL with unlimited shortlists returns the same clustering as one server.

**Redraw the figures of the paper.** The measured results are included, so no dataset is needed:

```bash
python plots/paper_figs.py --results results_paper/merged --out figures
python experiments/stats.py results_paper
```

The first command writes every figure to `figures/` as a PDF and a PNG file; the second one recomputes the numbers
quoted in the text of the paper and writes them to `results_paper/stats.txt`.

**Use Fig-means on your own data.**

```python
from figmeans import fit, data

X, g = data.synthetic(n=5000)                      # X: standardized attributes; g: group id (0..R-1) of every data point
clients = data.dirichlet_partition(g, n_clients=5, alpha=0.5, seed=0)   # client id of every data point
out = fit(X, g, 10, clients=clients, seed=0)       # K = 10 clusters, simulated HFL, parameters of the paper

labels, centers = out["labels"], out["centers"]
print(out["history"][-1])                          # loss J, SSE, largest proportion gap after the last round
print(out["comm"])                                 # communication rounds and bytes of the whole run
```

`fit(..., mode="central")` runs Fig-means with all data points on one server. With `bound="abs"` (the default), the
proportion of every group in a cluster may deviate from its proportion in the whole dataset by at most `eps`;
`bound="rel"` uses relative bounds, which the paper uses for the dataset with three groups.

## Full reproduction

### Requirements

- Python 3.10 or later with the packages in `requirements.txt`. All computations run on the CPU.
- The results of the paper were produced with Python 3.12.8, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1,
  numba 0.68.0, pandas 3.0.6, and matplotlib 3.11.2 on a machine with an Intel Core i7-10700 CPU and 16 GB of
  memory.
- The running times of the paper were measured with one thread. To do the same, set `OMP_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `NUMBA_NUM_THREADS=1` before the commands.

### Datasets

The five datasets are public in the UCI Machine Learning Repository (https://archive.ics.uci.edu; the page of each
dataset is linked in the table below) and are not redistributed here. `download_data.py` fetches them from UCI.

```bash
python scripts/download_data.py        # add --skip-large to skip US Census Data (1990), about 360 MB unpacked
python scripts/prepare_data.py
```

`prepare_data.py` keeps the numeric attributes listed below, drops constant attributes, standardizes every
attribute, and stores the protected attribute as group ids. The protected attribute is used only for counting.

| Name in the paper | UCI dataset | Data points | Attributes | Protected attribute |
|---|---|---|---|---|
| Bank | [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank.csv`) | 4,521 | 7: age, balance, day, duration, campaign, pdays, previous | marital status (3 groups) |
| Census | [Adult](https://archive.ics.uci.edu/dataset/2/adult) (`adult.data`) | 32,561 | 6: age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week | sex |
| Creditcard | [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 30,000 | 14: LIMIT_BAL, AGE, BILL_AMT1-6, PAY_AMT1-6 | sex |
| Diabetes | [Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) | 101,763 (records with gender Male or Female) | 8: time in hospital, numbers of lab procedures, procedures, medications, outpatient, emergency, and inpatient visits, and diagnoses | sex |
| Census1990 | [US Census Data (1990)](https://archive.ics.uci.edu/dataset/116/us+census+data+1990) | 1,000,000 (random sample of the 2,458,285 records) | 67: all attributes except `caseid` and `iSex` | sex |

Census1990 is used only in the running-time experiment.

### Running

Every experiment is one command of `experiments/run.py`. The commands append their results to CSV files in
`results/`, so delete a file before repeating its command.

```bash
# 1. Fairness weights of Fig-means, VFC, and FairKM on validation subsets
python experiments/run.py tune
python experiments/run.py tune --methods Ours --tag _tau --grid experiments/grid_tau.json
python experiments/run.py select --sse-cap 1.15       # writes results/choice.json

# 2. Experiments
python experiments/run.py main                        # all algorithms, K = 3..10, 20 runs
python experiments/run.py iter                        # metrics after every round
python experiments/run.py params                      # parameter sensitivity
python experiments/run.py ablation                    # Fig-means without one component
python experiments/run.py runtime --datasets Bank Census Creditcard Diabetes Census1990
python experiments/run.py comm                        # communication for 2 to 50 clients

# 3. Merge, numbers of the text, figures
python experiments/merge.py
python experiments/stats.py
python plots/paper_figs.py
```

The second `tune` command adds the settings of `experiments/grid_tau.json` (other percentiles for the threshold tau,
with a warm-up) to the validation results of Fig-means; `select` considers the settings of both commands.

- **Smoke test.** With `QUICK=1` in the environment (`$env:QUICK = "1"` in PowerShell), the commands of
  `experiments/run.py` and `merge.py` run on a small synthetic dataset in a few minutes. `stats.py` and
  `paper_figs.py` expect the datasets of the paper.
- **Jobs.** `--datasets`, `--methods`, `--seeds`, and `--tag` (a suffix of the output file) split a command into
  jobs that can run at the same time. We ran `main` as several jobs, which is why `results_paper/` holds several
  `main_*.csv` files. The `main` experiment took about 11.5 hours of single-thread computation in total, mostly for
  VFC and Fair-LP; every other command took between two minutes and about two hours.
- **Seeds.** Test runs use the seeds 100 to 119 (`main`), 100 to 102 (`iter`, `params`), 100 to 104 (`ablation`),
  and 100 (`runtime`, `comm`). A seed fixes the k-means++ initialization and the split of the data points over the
  clients. The validation subsets use the seeds 1000 to 1002, so the selection of the weights never sees a test run.
- **Selection rule.** `tune` runs every setting on three validation subsets per dataset (min(5000, 0.7 N) data
  points, K = 10). `select` applies one rule to Fig-means, VFC, and FairKM and picks one setting per algorithm for
  all datasets: keep the settings whose mean SSE is at most 1.15 times that of CDKM, then those whose mean
  proportion gap is at most 1.1 times the smallest one, and finally take the smallest mean maximum-to-average
  distance ratio. `python experiments/run.py pareto` prints the validation results of every setting.
- **Split over the clients.** The data points of every protected group are split over the M clients with
  proportions drawn from a Dirichlet distribution with concentration 0.5.

## Compared algorithms

All compared algorithms are re-implemented in Python from the descriptions in their papers, so that every algorithm
runs in one harness with the same data and metrics. The table lists where an implementation is simpler than the
original algorithm.

| Name | Reference | Fairness | Implementation in `figmeans/baselines/` |
|---|---|---|---|
| CDKM | Nie et al., IEEE TPAMI 2022 | none (reference for the SSE and the distances) | `cdkm.py`: single-point moves with the exact change of the SSE |
| Fair-LP | Bera et al., NeurIPS 2019 | group | `fair_lp.py`: *k*-means centroids, then a linear program that reassigns the data points under the bounds; the fractional solution is rounded to the largest entry, whereas the original uses an iterative rounding. Not run when the program has more than 5 x 10^6 variables |
| FairKM | Abraham et al., EDBT 2020 | group | `fairkm.py`: single-point moves on the SSE plus the balance term, with the weight `lam_f` x N |
| VFC | Ziko et al., AAAI 2021 | group | `vfc.py`: *k*-means version with the bound updates of the original; a pseudo-count of 1 keeps the soft group counts positive; the weight is `lam_v` x N / K |
| F3KM-H | our horizontal version of F3KM (Zhu et al., PACMMOD 2023) | group, federated | `f3km_h.py`: F3KM targets vertically partitioned data; here every client holds whole data points, moves are decided in blocks of 32 data points, and the counts are synchronized after every block (one communication round per block) |
| CDCS | Chhaya et al., AISTATS 2022 | individual | `cdcs.py`: coreset by sensitivity sampling (10% of the data points), greedy start, and a local search of 300 swaps; the coreset construction is simplified. Not run on more than 2 x 10^5 data points |
| TKM | Zhu et al., PVLDB 2026 | individual | `tkm.py`: nearest-centroid assignment and gradient steps on the tilted loss, at most 20 rounds as for every algorithm; because the attributes are standardized, the tilt is applied to the squared distance divided by the mean squared distance to the data mean |
| f-means | Jin et al., Applied Soft Computing 2026 | individual | `fmeans.py`: without the memory-efficient accelerator of the original |

Fig-means and F3KM-H run in the simulated HFL. The other algorithms cannot run on data spread over clients, so
they run on the pooled data.

## Result files

`results_paper/` holds the files written by the commands above. `results_paper/merged/` is the output of
`merge.py`, which the plotting script reads.

| Figure or table of the paper | Result file | Figure file | Command |
|---|---|---|---|
| Comparison of the three metrics at K = 10 | `merged/main.csv` (rows with `k` = 10) | `fig_k10.pdf` | `main` |
| Largest proportion gap against maximum-to-average distance ratio | `merged/main.csv` (rows with `k` = 10) | `fig_fairness_plane.pdf` | `main` |
| The three metrics for K from 3 to 10 | `merged/main.csv` | `fig_vary_k.pdf` | `main` |
| SSE after each round | `merged/iter.csv` | `fig_eff_conv.pdf` | `iter` |
| Total running time | `merged/runtime.csv` | `fig_eff_time.pdf` | `runtime` |
| Communication rounds and volume (table) | `comm_measured.csv` | - | `comm` |
| Ablation | `merged/ablation.csv` | `fig_abl_variants.pdf` | `ablation` |
| Parameter sensitivity | `merged/params.csv` | `fig_abl_params.pdf` | `params` |

Other files:

- `stats.txt`: the numbers quoted in the text of the paper (output of `stats.py`), including the table of the
  communication rounds and volume.
- `tune_<dataset>.csv`, `tune_<dataset>_tau.csv`: validation results of every setting (the two `tune` commands).
- `choice.json`, `choice_report.txt`: the selected weights and the table behind the selection.
- `main_<dataset>_base*.csv`, `main_<dataset>_tuned*.csv`: the jobs of the `main` experiment (algorithms without
  and with selected weights; the numbers split the 20 runs).
- `iter_*.csv`, `params_*.csv`, `ablation_*.csv`, `runtime.csv`: per-dataset files of the other commands.
- `sweeps_*.csv`: SSE and fairness of VFC and FairKM for other weights, also written by `params`; not reported in
  the paper.

Columns of the result files:

| Column | Meaning |
|---|---|
| `method`, `dataset`, `k`, `seed`, `n` | algorithm, dataset, number of clusters, seed, number of data points |
| `status` | `OK`, or `OOM` for a run beyond the size limit of the algorithm (not attempted) |
| `time`, `iterations`, `time_per_iter` | running time in seconds, number of rounds, time per round |
| `sse` | sum of squared errors |
| `prop_gap` | largest proportion gap: largest difference between the proportion of a group in a cluster and in the whole dataset |
| `max_d` | mean over the clusters of the largest distance from the centroid to a data point of the cluster |
| `variance`, `n_clusters_used` | variance of the distances (not reported in the paper); number of non-empty clusters |
| `comm_rounds`, `comm_up_bytes`, `comm_down_bytes` | communication rounds and bytes of the whole run (federated algorithms) |
| `comm_accepted`, `comm_rejected` | number of moves approved by the server; unused (always 0) |
| `rel_error`, `base_ratio` | SSE divided by that of CDKM, and the distance ratio of CDKM, on the same data and seed |

The maximum-to-average distance ratio of the paper is `max_d / sqrt(sse / n)`, and the normalized SSE is `sse`
divided by the `sse` of CDKM for the same dataset, seed, and `k`; `stats.py` and `paper_figs.py` compute both.

## Parameters and names

| Parameter in the paper | Name in the code | Value in the paper |
|---|---|---|
| Number of clusters K | `k` | 10 (3 to 10 in the experiment on K) |
| Number of clients M | number of distinct ids in `clients` | 5 (2 to 50 in the communication experiment) |
| Weight of the group regularization term, lambda_G | `lam_g` | 1000 (selected) |
| Growth of the weights of distant data points, gamma | `gamma` | 5 (selected) |
| Threshold tau | `tau_q` | 80th percentile of the initial values of u_i (`tau_q = 0.8`) |
| Tolerance epsilon of the bounds | `eps`, `bound="abs"` | 0.05 |
| Relative bounds, delta (Bank) | `delta`, `bound="rel"` | 0.2 |
| Shortlist length Q | `m_top` | 32 |
| Shortlist exchanges per round S | `sel_rounds` | 3 |
| Steps of a centroid per round T | `inner_iter` | 5 |
| Halvings of a step B | `max_trials_bt` in `_refine` | 30 |
| Constant sigma of the step condition | `sigma` in `_refine` | 1e-4 |
| Maximum number of rounds | `max_iter` | 20 |
| Weight of VFC | `lam_v` | 2 (selected) |
| Weight of FairKM | `lam_f` | 10^4 (selected) |

Fig-means stops when the server approves no move and no centroid moves by more than 1e-7.

| Term in the paper | Name in the code and in the result files |
|---|---|
| Fig-means | `Ours` (the figures print it as Fig-means) |
| Group regularization term | `group_penalty`; ablation variant `w/o group penalty` |
| Larger weights of distant data points | `weight`; ablation variant `w/o individual weight` |
| Verification by the server | `server_select`; ablation variant `w/o server selection` |
| Kind of a move (a, b, g) | bucket |
| Shortlist | the `m_top` cheapest candidates of every bucket |
| Reassignment step | `build_buckets` and `greedy_moves` |
| Centroid shift step | `_refine` |
| Largest proportion gap | `prop_gap` |
| Maximum-to-average distance ratio | `max_d / sqrt(sse / n)` |

## Notes on this release

- **Same code as in the paper.** The algorithms and the experiment scripts are the code that produced the results
  of the paper. For this release, we renamed files, moved the self-test of the driver to `tests/`, turned the
  communication script into the `comm` command, rewrote comments, and removed an earlier version of Fig-means and
  algorithms that the paper does not compare. After these edits, every algorithm returns the same assignments and
  centroids as before on identical inputs, and the figures drawn from `results_paper/` are identical to those in
  the paper.
- **Defaults.** The defaults of `fit` and of `registry.DEFAULTS` are set to the selected weights (gamma = 5 for
  Fig-means, 2 for VFC, 10^4 for FairKM). The experiments do not rely on them: they read `results/choice.json`.
- **Simulated HFL.** The clients are index sets of one array on one machine, and the messages are counted, not
  sent. The initial centroids (k-means++), the scale s0^2, and the threshold tau are computed from all data points
  before the first round, and the communication counters start with the first round.
- **Validation grid.** Besides the weights, the validation grid of Fig-means contains settings with a warm-up
  (`warm = 3`: three first rounds without the fairness terms) and with other percentiles for tau. The selection rule
  chose the setting without warm-up and with the 80th percentile.
- **Size limits.** `OOM` in `runtime.csv` marks the two runs on Census1990 that are beyond the size limits of
  Fair-LP and CDCS; they were not attempted.
- **Reproducibility.** With the same package versions, the assignments are determined by the seeds. Other versions
  of scikit-learn or NumPy may change the k-means++ initialization and thus single runs. Running times depend on
  the machine.
- **Options that are off in the paper.** `warm`, `init_lloyd` (Fig-means), and `batch_frac` (TKM) are kept so that
  the validation runs can be repeated.

## Citation

The paper is under review. The citation will be added here once it is published.
