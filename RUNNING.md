# Running the experiments

Run every command from the repository root, inside the environment from `environment.yml`. All inputs and outputs use relative paths: `data/`, `models/`, `embeddings/`, `baselines/` and `outputs/` (all git-ignored).

**Contents:** [Tests](#tests) · [Hardware](#hardware-and-environment) · [1 Data](#1-data-and-embeddings) · [2 Baselines](#2-baselines) · [3 Tuning](#3-hyperparameter-tuning-optional) · [4 Shared training](#4-shared-training-rq1-and-rq2) · [5 RQ1](#5-rq1-geometry) · [6 RQ2](#6-rq2-downstream-performance) · [7 RQ3](#7-rq3-sensitivity) · [8 Export](#8-result-tables)

## Tests

The tests need no data, downloads or GPU. They use small synthetic inputs and take about five minutes on one CPU core.

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

The production commands below were checked for paths, arguments and resolved settings. They were not rerun in full from this repository.

## Hardware and environment

Training, the LMNN baseline, the evaluations and the coupling diagnostics were run on NVIDIA GPUs with 24 GB of memory. Most jobs requested 32 GB of host memory, some requested 64 GB and one 80 GB. The scripts also run on CPU, which is only practical for small inputs. For CPU use, set `JAX_PLATFORMS=cpu` and replace `--bootstrap_backend gpu` with `cpu`. The exact last bits of the results depend on the GPU model, the CUDA libraries and the XLA flags.

Two settings affect numerical results:

- The RQ3 training runs and their coupling diagnostics used `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`. The RQ1 and RQ2 runs did not, with one exception: the Gaussian kernel runs for BGE on AG News at full rank, including their tuning and evaluation.
- `src/lda_precompute.py` pins BLAS to one thread and the Haswell OpenBLAS kernel.

The loops below run serially. Every iteration is independent unless noted, so they can be distributed over several GPUs.

Conventions: model aliases are `word2vec glove fasttext mpnet bge`. `--d_out 0` and `--rank 0` mean the full input dimension (300 for static embeddings, 768 for MPNet, 1024 for BGE).

## 1. Data and embeddings

```bash
python src/dl_data.py         # data/{ag_news,dbpedia_14}, pinned dataset revisions
python src/dl_hf_models.py    # models/{all-mpnet-base-v2,bge-large-en-v1.5}, pinned model revisions
```

Static vectors are not downloaded automatically. Put these files in `models/`, then convert them:

| File | Source |
| --- | --- |
| `GoogleNews-vectors-negative300.bin.gz` | [word2vec](https://code.google.com/archive/p/word2vec/) |
| `glove.840B.300d.txt` (unzipped) | [GloVe](https://nlp.stanford.edu/projects/glove/) |
| `crawl-300d-2M-subword.bin` (unzipped) | [fastText](https://fasttext.cc/docs/en/english-vectors.html) |

```bash
python src/convert_static_vectors.py
```

The original conversion to gensim format was not recorded, so this script is a reconstruction. The model revisions are those of the local copies used for the experiments.

```bash
for dataset in ag_news dbpedia_14; do
  python src/generate_embeddings.py --dataset $dataset \
    --models word2vec glove fasttext all-mpnet-base-v2 bge-large-en-v1.5
done
```

Output: `embeddings/{dataset}/{model}/{train,test}.npz`, each with `pooled` (float32, L2-normalized rows) and `labels` (int32). All models see the same text, truncated to 382 MPNet tokens.

## 2. Baselines

Requires the embeddings. PCA and identity need no precomputation.

```bash
# Fisher LDA, rank = n_classes - 1
for dataset in ag_news dbpedia_14; do
  python src/lda_precompute.py --dataset $dataset
done

# LMNN, 500 L-BFGS iterations
for model in word2vec glove fasttext mpnet bge; do
  for rank in 0 64 128; do
    python src/lmnn_gpu_precompute.py --dataset ag_news --embedding_model $model --rank $rank
    python src/lmnn_gpu_precompute.py --dataset dbpedia_14 --embedding_model $model --rank $rank
  done
  python src/lmnn_gpu_precompute.py --dataset ag_news --embedding_model $model --rank 3   # RQ3 only
done
```

Output: `baselines/lda/` and `baselines/lmnn/`, each matrix with a `.meta.json` file. Fits that stop without converging are saved as `*.unconverged.npy` and are not used by the evaluations.

**FastText on DBpedia at ranks 64 and 128.** Both original fits stopped early after a failed line search, at iterations 121 and 122. They were restarted from the last accepted iterate with a fresh L-BFGS history, and the float32 solve was then continued in float64 as for the other fits. To do the same for a fit that stops this way:

```bash
for rank in 64 128; do
  python src/lmnn_gpu_precompute.py \
    --restart_from baselines/lmnn/lmnn_dbpedia_14_fasttext_rank$rank.unconverged.npy
done
```

Settings are read from the saved metadata. Whether and where the line search fails depends on the hardware, so a fresh run may converge directly or reach a slightly different solution. The original intermediate iterates are not included.

## 3. Hyperparameter tuning (optional)

The selected values are in [`experiments/rq1_rq2_shared/hyperparameters.csv`](experiments/rq1_rq2_shared/hyperparameters.csv), so this step can be skipped. `epsilon` has no effect on the two kernel objectives.

```bash
for spec in "ag_news 4" "dbpedia_14 14"; do
  set -- $spec
  python experiments/rq1_rq2_shared/tune.py         --dataset $1 --n_classes $2
  python experiments/rq1_rq2_shared/tune_mean.py -- --dataset $1 --n_classes $2
  python experiments/rq1_rq2_shared/tune_mmd.py  -- --dataset $1 --n_classes $2
done
```

Defaults, shared by all studies: all five models, `--rank 64 128 0`, 100 TPE trials with sampler seed 0, training seed 0, 20 passes, and precision@100 on a 10% selection split of the training data as the objective. The grids are `lr` ∈ {1, 2, 5}×10ⁿ from 5e-5 to 5e-3, `reg_lambda` ∈ {0} ∪ {1, 2, 5}×10ⁿ from 5e-5 to 5e-2, and for the Sinkhorn objective `epsilon` from 0.01 to 10 with one significant digit. Test data are never used.

Without `epsilon`, the two kernel objectives have only 7 × 11 = 77 possible configurations. The sampler often proposes one it has already tried, and repeats within a run reuse the cached result, so each study covered 30–44 distinct configurations. Seven of the Gaussian kernel studies on DBpedia were resumed and log 200 trials, but these are mostly repeats: they cover 40–44 distinct configurations, and the best one was already among the first 100 trials.

Output: `outputs/tuning/{sinkhorn,mean,mmd}/`.

## 4. Shared training (RQ1 and RQ2)

RQ1 and RQ2 analyse the same trained metrics, so this step runs once. There are 90 configurations (3 objectives × 2 datasets × 3 output dimensions × 5 models) with 5 seeds each.

| Objective | Entry point | Runtime patch |
| --- | --- | --- |
| `sinkhorn` (OT) | `run.py --objective sinkhorn` | none |
| `mean` (linear kernel) | `run.py --objective mean` | `src/mean_objective.py` |
| `mmd` (Gaussian kernel) | `run_mmd.py` | `src/mmd_objective.py` |

Fixed settings, set as defaults in these entry points: 20 passes, batch size 128, at most 100 Sinkhorn iterations, 10% validation split, and seeds 0–4 for the split, diagnostics and batches. Every 100 updates, and at update 0, precision@100 is computed on the validation split. The checkpoint with the best value is kept.

```bash
tail -n +2 experiments/rq1_rq2_shared/hyperparameters.csv |
while IFS=, read -r objective dataset n_classes model d_out lr epsilon reg_lambda; do
  case $objective in
    mmd) script="experiments/rq1_rq2_shared/run_mmd.py" ;;
    *)   script="experiments/rq1_rq2_shared/run.py --objective $objective" ;;
  esac
  unset XLA_FLAGS
  if [ "$objective,$dataset,$model,$d_out" = "mmd,ag_news,bge,0" ]; then
    export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
  fi
  out=outputs/rq1_rq2/$objective/$dataset/d_out$d_out
  python $script --ot_diag_dir $out/ot_diag -- \
    --dataset $dataset --n_classes $n_classes --models $model --d_out $d_out \
    --lr $lr --epsilon $epsilon --reg_lambda $reg_lambda \
    --save_L_dir $out/saved_metrics --save_run_data_dir $out/run_data < /dev/null
done
unset XLA_FLAGS
```

Output per run: the selected transform `saved_metrics/{model}_seed{s}.npy`, the training history `run_data/{model}_seed{s}.npz`, and the diagnostics `ot_diag/{model}_seed{s}.npz` (singular values at each checkpoint, and for `sinkhorn` also the OT costs and coupling KL divergences).

## 5. RQ1: geometry

Requires steps 2 and 4. Run the commands in this order.

```bash
# participation ratios of all learned metrics and of LMNN and LDA
python experiments/rq1_geometry/spectra.py

# couplings on validation batches of the selected OT metrics
python experiments/rq1_geometry/val_couplings.py --group rq1_ag --val_precision
python experiments/rq1_geometry/val_couplings.py --group rq1_db --val_precision
python experiments/rq1_geometry/aggregate.py --groups rq1_ag rq1_db

# share of each divergence explained by the difference of batch means
python experiments/rq1_geometry/mean_gap_discussion_table.py
```

Output: `outputs/rq1_geometry/pr_by_method.csv`, `val_couplings/` and `mean_gap/`. `val_couplings.py` recomputes the logged training diagnostics and records the deviations. `mean_gap_discussion_table.py` first checks that it reproduces the stored divergences and stops if it does not, so run both on the same GPU model, with the XLA flags of the training runs.

## 6. RQ2: downstream performance

Requires steps 2 and 4. All evaluations use the test split, 5 seeds, and a paired two-level bootstrap with 5,000 replicates and seed 2026 (the default).

```bash
for spec in "ag_news 4" "dbpedia_14 14"; do
  set -- $spec
  for d_out in 64 128 0; do
    T=outputs/rq1_rq2
    OT=$T/sinkhorn/$1/d_out$d_out/saved_metrics
    LIN=$T/mean/$1/d_out$d_out/saved_metrics
    RBF=$T/mmd/$1/d_out$d_out/saved_metrics
    OUT=outputs/rq2_downstream/$1/d_out$d_out
    for model in word2vec glove fasttext mpnet bge; do
      COMMON="--dataset $1 --n_classes $2 --models $model"
      BOOT="--bootstrap --bootstrap_backend gpu"
      LMNN="--eval_LMNN --lmnn_rank $d_out"
      summary=summary_metrics_$model.csv

      # OT vs identity, PCA and LMNN
      python src/eval_learned_metric.py $COMMON $LMNN $BOOT \
        --metrics_dir $OT --out_dir $OUT --summary_csv $OUT/$summary
      # retrieval within the test split, query excluded
      python experiments/rq2_downstream/eval_learned_metric_within_split.py $COMMON $LMNN $BOOT \
        --metrics_dir $OT --out_dir $OUT/within_split --summary_csv $OUT/within_split/$summary
      # OT vs LDA
      python experiments/rq2_downstream/eval_learned_metric_lda.py $COMMON $BOOT \
        --metrics_dir $OT --out_dir $OUT/lda --summary_csv $OUT/lda/$summary
      # linear kernel vs OT, Gaussian kernel vs both
      python experiments/rq2_downstream/eval_mean_vs_ot.py $COMMON $BOOT \
        --metrics_dir $LIN --ot_metrics_dir $OT --out_dir $OUT/linear --summary_csv $OUT/linear/$summary
      if [ "$1,$model,$d_out" = "ag_news,bge,0" ]; then export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false; fi
      python experiments/rq2_downstream/eval_mmd.py $COMMON $BOOT \
        --metrics_dir $RBF --sinkhorn_metrics_dir $OT --centroid_metrics_dir $LIN \
        --out_dir $OUT/gaussian --summary_csv $OUT/gaussian/$summary
      unset XLA_FLAGS

      # peak kNN accuracy, each method at its own best k (reads the kNN curves written above)
      python experiments/rq2_downstream/eval_knn.py $COMMON $LMNN \
        --metrics_dir $OT --curve_dir $OUT --out_dir $OUT/knn --bootstrap_backend gpu
      python experiments/rq2_downstream/knn_best_lda.py $COMMON --metrics_dir $OT --out_dir $OUT/lda
      python experiments/rq2_downstream/knn_best_ot_role_mmd.py $COMMON \
        --sinkhorn_metrics_dir $OT --linear_metrics_dir $LIN --gaussian_metrics_dir $RBF \
        --curve_dir $OUT/gaussian --out_dir $OUT/knn_kernels
    done
  done
done
```

Settings that differ by dataset are derived from the label counts:

| | AG News | DBpedia |
| --- | ---: | ---: |
| Largest *k*, test queries against the training set | 30,000 | 40,000 |
| Largest *k* within the test split, query excluded | 1,899 | 4,999 |
| LDA rank | 3 | 13 |

kNN accuracy uses *k* up to 1,000. Each evaluator draws its bootstrap replicates from its own seeded generator, so intervals for the same quantity can differ slightly between scripts.

**Probe fits.** The logistic regression probe is fitted with L-BFGS until its tolerance of 1e-4. The original runs used a limit of 1,000 iterations, and fits that reached it were refitted later with a higher limit. `--probe_max_iter` now defaults to 100,000, which gives those refits directly and leaves all other fits unchanged.

## 7. RQ3: sensitivity

Requires steps 1 and 2. The sweep covers AG News with all combinations of 13 values of ε, 3 batch sizes, 4 output dimensions, 5 models and 5 seeds (3,900 runs).

Fixed settings, set as defaults in `run.py`: 10 passes, `lr` 0.005, `reg_lambda` 0.002, at most 100 Sinkhorn iterations. Checkpoints are selected by an exponentially weighted average of the validation loss, which is computed on one fresh batch per update (`src/ewma_selection.py`). Checkpoints are 400, 100 and 25 updates apart for batch sizes 32, 128 and 512, and update 0 is not eligible.

```bash
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
for eps in 0.01 0.02 0.05 0.1 0.2 0.5 1 2 5 10 20 50 100; do
  for bs in 32 128 512; do
    for d_out in 3 64 128 0; do
      out=outputs/rq3/sweep/train/eps${eps}_bs${bs}_d${d_out}
      for model in word2vec glove fasttext mpnet bge; do
        python experiments/rq3_sensitivity/run.py --ot_diag_dir $out/ot_diag -- \
          --models $model --epsilon $eps --batch_size $bs --d_out $d_out \
          --save_L_dir $out/saved_metrics --save_run_data_dir $out/run_data
      done
    done
  done
done

# iteration limit 5000 instead of 100, at eps 0.01 and d_out 64
for bs in 128 512; do
  out=outputs/rq3/maxiter5000/train/eps0.01_bs${bs}_d64
  for model in word2vec fasttext mpnet; do
    python experiments/rq3_sensitivity/run_maxiter.py -- \
      --models $model --batch_size $bs \
      --save_L_dir $out/saved_metrics --save_run_data_dir $out/run_data
  done
done
unset XLA_FLAGS
```

`run_maxiter.py` stops after the last checkpoint (update 2,100 of 2,110 for batch size 128, and 525 of 528 for 512). Later updates cannot be selected, so the saved metrics are the same as after the full budget.

Evaluation of both sets. `--nmi_bootstrap shared` gives the order of random draws used for these runs.

```bash
for set in sweep maxiter5000; do
  for train in outputs/rq3/$set/train/eps*; do
    cell=$(basename $train)
    out=outputs/rq3/$set/eval/$cell
    for model in word2vec glove fasttext mpnet bge; do
      ls $train/saved_metrics/${model}_seed*.npy > /dev/null 2>&1 || continue
      python src/eval_learned_metric.py --dataset ag_news --n_classes 4 --models $model \
        --metrics_dir $train/saved_metrics --out_dir $out --summary_csv $out/summary_metrics_$model.csv \
        --eval_LMNN --lmnn_rank ${cell##*_d} --eval_LDA \
        --bootstrap --bootstrap_backend gpu --nmi_bootstrap shared
    done
  done
done
```

Convergence, participation ratios and scalar indicators:

```bash
python experiments/rq3_sensitivity/sweep_runs.py
python experiments/rq3_sensitivity/sweep_scalars.py
python experiments/rq3_sensitivity/sweep_runs.py --no_diag \
  --train_dir outputs/rq3/maxiter5000/train --out_dir outputs/rq3/maxiter5000/summaries
```

Paired comparison of the two iteration limits, which needs one evaluation per seed:

```bash
for bs in 128 512; do
  cell=eps0.01_bs${bs}_d64
  for model in word2vec fasttext mpnet; do
    for seed in 0 1 2 3 4; do
      for limit in 100 5000; do
        [ $limit = 100 ] && set=sweep || set=maxiter5000
        out=outputs/rq3/eval_per_seed/limit$limit/$cell/${model}_seed$seed
        mkdir -p $out/metrics
        cp outputs/rq3/$set/train/$cell/saved_metrics/${model}_seed$seed.npy $out/metrics/
        python src/eval_learned_metric.py --dataset ag_news --n_classes 4 --models $model \
          --metrics_dir $out/metrics --out_dir $out --summary_csv $out/summary_metrics_$model.csv
      done
    done
  done
done
python experiments/rq3_sensitivity/paired_seed_diffs.py
```

Coupling diagnostics for the sweep:

```bash
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
python experiments/rq1_geometry/val_couplings.py --group sweep_ag --xla_no_triton_gemm
python experiments/rq1_geometry/aggregate.py --groups rq1_ag rq1_db sweep_ag
python experiments/rq3_sensitivity/mean_gap_sweep.py
unset XLA_FLAGS
```

## 8. Result tables

The tables in `results/` can be rebuilt from the outputs above. New tables go to `outputs/export/`, so the included files are not overwritten.

```bash
python results/export_results.py downstream
python results/export_results.py sweep
python results/export_results.py maxiter
```

[`README.md`](README.md#results) describes every file and how the included versions were corrected.
