# Supervised Linear Metric Learning for Text Embeddings with Minibatch Sinkhorn Divergences

Hello! This is the repository for my MSc thesis, _Supervised Linear Metric Learning for Text Embeddings with Minibatch Sinkhorn Divergences_. 

I'll add a link to my thesis once it's on the uOttawa website.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | data, embeddings, training, objectives, baselines, evaluation |
| `experiments/rq1_rq2_shared/` | RQ1/RQ2 tuning, training, selected hyperparameters |
| `experiments/rq1_geometry/` | participation ratios, couplings, mean gap |
| `experiments/rq2_downstream/` | baseline and kernel evaluations |
| `experiments/rq3_sensitivity/` | AG News sweep, diagnostics, 5,000-iteration runs |
| `results/` | selected tables and `export_results.py` |
| `tests/` | tests on synthetic data |

RQ1 and RQ2 share metrics selected by validation precision@100. RQ3 is AG News only and selects checkpoints by a moving average of validation loss.

## Setup

```bash
conda env create -f environment.yml
conda activate ot-ground-metrics
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

`environment.yml` targets Linux (x86-64) with CUDA 12 and is untested on a fresh install. [`RUNNING.md`](RUNNING.md) has all experiment commands. Full runs need a GPU. The sweep alone has 3,900 training runs.

## Results

Raw outputs (embeddings, matrices, histories, full curves) are omitted for size. Unchanged files are direct copies, and derived files come from `results/export_results.py` ([`RUNNING.md`](RUNNING.md#8-result-tables)).

| File | Contents | Status |
| --- | --- | --- |
| `results/rq1_geometry/pr_by_method.csv` | participation ratios by metric | unchanged |
| `results/rq1_geometry/val_couplings/rq1_table.csv` | RQ1 coupling summaries | unchanged |
| `results/rq1_geometry/mean_gap/{per_run,mean_gap_table}.csv` | RQ1 mean-gap shares (per run and summary) | unchanged |
| `results/rq2_downstream/absolute_performance.csv` | OT and baseline scores | derived, probes refitted |
| `results/rq2_downstream/ot_vs_baselines.csv` | OT minus baselines with CIs | derived, probes refitted |
| `results/rq2_downstream/kernels_vs_ot.csv` | linear and Gaussian kernel comparisons with CIs | derived |
| `results/rq2_downstream/peak_knn_{baselines,lda,kernels}.csv` | peak kNN accuracy with CIs | derived |
| `results/rq3_sensitivity/{sweep,maxiter5000}_runs.csv` | sweep (3,900) and 5,000-iteration (30) run diagnostics | derived |
| `results/rq3_sensitivity/sweep_scalars.csv` | sweep configuration means (780) | derived, probes refitted |
| `results/rq3_sensitivity/mean_gap/per_run.csv` | sweep mean-gap shares | unchanged |
| `results/rq3_sensitivity/val_couplings/sweep_eps*_table_lr5e-3.csv` | sweep coupling summaries | unchanged |
| `results/rq3_sensitivity/paired_seed_diffs{,_summary}.csv` | 5,000 minus 100 iterations (per seed and summary) | derived, probes refitted |
| `results/rq3_sensitivity/probe_refits.csv` | original and refitted probes (RQ2 and RQ3) | derived |

### Reading the tables

- In `kernels_vs_ot.csv`, "learned" is the kernel in the `kernel` column. Everywhere else it is OT.
- Full dimension is written `0`, `d_in` or the actual width (300, 768 or 1,024). RQ1 coupling and mean-gap tables call this column `rank`.
- `ot_vs_baselines.csv` and `peak_knn_*.csv` report OT minus the comparison. `paired_seed_diffs*.csv` report 5,000 minus 100 iterations.
- In `kernels_vs_ot.csv`, `delta_ot` is linear minus OT, `delta_sinkhorn` is Gaussian minus OT, and `delta_centroid` is Gaussian minus linear. **This sign is the reverse of the thesis tables (OT minus comparison).**
- Curves include *k* = 1, 5, 10, 50, 100, 500, 1,000 and the last depth *R* (kNN stops at 1,000). I ran all *k* up to those depths for the thesis and kept this subset.
- Against the training set, *R* is 30,000 for AG News and 40,000 for DBpedia. Within the test split (excluding the query), *R* is 1,899 and 4,999.
- `absolute_performance.csv` (`learned_std`) and `sweep_scalars.csv` (`*_sd`) give population SD over the 5 seeds. The coupling tables give sample `std` and `se` over `n_runs`.
- `ci_lower` and `ci_upper` are 95% percentile intervals from the paired bootstrap described in the thesis (5,000 replicates), and `simul_ci_*` are bands over the whole curve.
- In the mean-gap tables, `pct_ratio_of_means` (averaged as `pct_ratio_of_means_mean`) is the share reported in the thesis.

### Refitted probes and excluded runs

- None of the 450 RQ1/RQ2 runs, 3,900 sweep runs or 30 5,000-iteration runs were excluded.
- Original evaluations capped logistic-regression probes at 1,000 L-BFGS iterations. Fits that hit 1,000 were refitted at 20,000 iterations (100,000 for 5 fits) and replaced.
- In RQ2, 4 FastText baseline fits were replaced (AG News PCA at 64 and 128, AG News LMNN at 128, DBpedia PCA at 64). They are marked in `probe_refit`, and both probe scores, differences and intervals were updated.
- In RQ3, macro-F1 was replaced for 842 of 3,900 sweep fits (268 of 780 configurations, counted in `n_probe_refits`) and 20 of 30 5,000-iteration runs. One fit (FastText, ε 0.2, batch size 32, *d*_out 3, seed 1) still missed tolerance at 100,000 iterations.
- Both versions are in `results/rq3_sensitivity/probe_refits.csv`. To rebuild the included tables from original outputs with `results/export_results.py`, pass `--refit_dirs` for RQ2 and `--probe_refits results/rq3_sensitivity/probe_refits.csv` for RQ3.

## Limitations

- The code is meant to be run on Linux. On macOS, the peak memory printed at the end of a run is about 1,000 times too high. I didn't test Windows because I don't like it.
- Results probably won't match to the last digit on other hardware. GPU model, CUDA libraries and XLA flags all affect floating-point results.
- I didn't save the commands I used to convert the pretrained word2vec, GloVe and fastText vectors to gensim's format. I wrote `src/convert_static_vectors.py` afterwards to do the same thing.
- Two LMNN fits (FastText on DBpedia at 64 and 128) were restarted from intermediate iterates not included here ([`RUNNING.md`](RUNNING.md#2-baselines)).
- Datasets and pretrained models come from their original sources under their own licences.
