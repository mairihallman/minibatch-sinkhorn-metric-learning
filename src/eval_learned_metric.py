#!/usr/bin/env python
"""Downstream evaluation of saved L matrices against baselines.

Evaluates {model}_seed*.npy under --metrics_dir (skipping files whose shape differs from
the first) on --split (default: test) and reports mean and std across seeds. Baselines
are identity, PCA (fitted on train when d_out < d_in), LMNN (--eval_LMNN,
baselines/lmnn/ at --lmnn_rank), and Fisher LDA (--eval_LDA, baselines/lda/ at rank
n_classes - 1 regardless of d_out).

Metrics:
  - kNN accuracy against the training set for k in 1..--knn_max_k (default: 1,000)
  - precision@k and MAP@k against the training set and within-split (self-excluded)
  - k-means clustering (k = n_classes): cluster accuracy, NMI (arithmetic), and ARI
  - L2-penalized logistic regression probe fitted on train: accuracy and macro-F1

For precision and MAP, max k defaults to the size of the smallest training class
(against the training set) and the size of the smallest evaluation class minus one
(within-split). On the test split, this gives 30,000/1,899 for AG News and 40,000/4,999
for DBpedia.

With --bootstrap, computes paired two-level bootstrap percentile CIs (default: 5,000
replicates, seed 2026, 95% level):
  - Each replicate resamples the valid training seeds with replacement and resamples
    evaluation queries with replacement within each class, keeping class sizes fixed.
    The learned metric and baseline share a query sample, so each difference is paired.
  - Held fixed in every replicate: the learned and baseline matrices, reference sets,
    fitted probes, cluster assignments, peak k values, and (when n_classes > 8, such as
    DBpedia) the cluster-to-class matchings.
  - On a curve metric, every k uses the same replicates.
  - Metrics draw from one shared generator in order: knn, precision,
    precision_within_split, map, map_within_split, probe_acc, cluster_acc, nmi, ari,
    probe_macro_f1. By default (--nmi_bootstrap own), NMI uses its own generator seeded
    with --bootstrap_seed. With --nmi_bootstrap shared, NMI uses the shared generator.
  - For delta_* rows on curve metrics, a simultaneous sup-t band covers the whole
    bootstrapped curve (1..max_k or --bootstrap_k) at once. c_simul is its critical
    value. c_simul and simul_ci_* are blank for learned rows and for metrics without k.

Outputs under --out_dir:
  - {model}_{knn,precision,precision_within_split,map,map_within_split}_curve.csv:
    k,full_rank,pca,lmnn,lda,learned_mean,learned_std. pca is blank unless d_out < d_in;
    lmnn and lda are blank without --eval_LMNN and --eval_LDA
  - summary_metrics.csv (one file for all models; --summary_csv changes the path):
    model,metric,k,full_rank,pca,lmnn,lda,learned_mean,learned_std. MAP rows cover
    --map_at_k; clustering rows set k to n_classes; probe rows leave k blank
  - {model}_bootstrap_ci.csv (--bootstrap only):
    model,metric,k,quantity,point_estimate,ci_lower,ci_upper,n_seeds,n_bootstrap,
    bootstrap_seed,ci_level,c_simul,simul_ci_lower,simul_ci_upper. quantity is learned
    or delta_<baseline> (learned minus baseline). delta_full requires d_out == d_in,
    delta_pca d_out < d_in, delta_lmnn --eval_LMNN, and delta_lda --eval_LDA
  - {model}_knn_best_bootstrap_ci.csv (--bootstrap only):
    model,metric,k_learned,baseline,k_baseline,quantity,point_estimate,ci_lower,
    ci_upper,n_seeds,n_bootstrap,bootstrap_seed,ci_level. Evaluates each method at its
    own best k (smallest k on ties) with seed bootstrap_seed + 1. quantity is learned,
    baseline, or delta. When d_out < d_in, full's baseline row still gets a CI while its
    delta row leaves ci_lower and ci_upper blank

Example:
  python src/eval_learned_metric.py \\
    --dataset ag_news --n_classes 4 --models word2vec glove fasttext mpnet bge \\
    --metrics_dir outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics \\
    --out_dir outputs/rq2_downstream/ag_news/d_out64
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import copy
import csv
import functools
import glob
import itertools
import math
import re
import time

import numpy as np
import threadpoolctl
import jax
import jax.numpy as jnp
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from jaxopt import LBFGS
from jaxopt.objective import l2_multiclass_logreg_with_intercept

from metric_learning import (
    load_subset_pooled,
    knn_correct_per_query,
    retrieval_per_query,
    pca_projection,
    format_duration,
    get_max_memory_mb,
)

MODEL_REGISTRY = {
    "word2vec":  ("word2vec",         300),
    "glove":     ("glove",            300),
    "fasttext":  ("fasttext",         300),
    "mpnet":     ("all-mpnet-base-v2", 768),
    "bge":    ("bge-large-en-v1.5",           1024),
}

_SIMUL_SE_FLOOR = 1e-12  # a delta column w/ ~zero spread would otherwise own the standardized max

# conservative cap on GPU working set for the dense-curve bootstrap
# (query_w block + staged seed/baseline columns + product); arithmetic in _auto_block_b
_BOOTSTRAP_VRAM_BUDGET = 4 * (1 << 30)


def _min_class_count(labels, n_classes):
    # balanced ag/db, so min == per-class size; min keeps it honest if not balanced
    return int(np.bincount(np.asarray(labels), minlength=n_classes).min())


def _find_seed_paths(metrics_dir, model):
    """Return {model}_seed*.npy paths under metrics_dir, sorted by integer seed index.
    Names not ending in _seed<int>.npy (such as *_failed.npy) sort first."""
    paths = glob.glob(os.path.join(metrics_dir, f"{model}_seed*.npy"))

    def _seed_num(p):
        m = re.search(r"_seed(\d+)\.npy$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    return sorted(paths, key=_seed_num)


def _write_curve_csv(path, ks, full_vals, pca_vals, learned_mean, learned_std,
                      lmnn_vals=None, lda_vals=None):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "full_rank", "pca", "lmnn", "lda", "learned_mean", "learned_std"])
        for i, k in enumerate(ks):
            full_v = "" if full_vals is None else full_vals[i]
            pca_v = "" if pca_vals is None else pca_vals[i]
            lmnn_v = "" if lmnn_vals is None else lmnn_vals[i]
            lda_v = "" if lda_vals is None else lda_vals[i]
            writer.writerow([k, full_v, pca_v, lmnn_v, lda_v, learned_mean[i], learned_std[i]])


def _streamed_curve_sums(train_emb, train_lab, eval_emb, eval_lab, seed_Ls, baselines,
                          max_k, metric, query_chunk):
    """Compute per-seed and baseline retrieval curves in chunks of query_chunk queries.

    Accumulates float64 sums across chunks to avoid holding a full (N, max_k) array in
    memory (e.g. precision and MAP against the training set on DBpedia). Cannot be used
    when eval_emb is train_emb (--split train), because chunking breaks self-exclusion
    in retrieval_per_query. Expects L matrices in seed_Ls and [(label, L), ...] in
    baselines. Returns float32 (seed_curves, baseline_curves): (n_seeds, max_k) and
    {label: (max_k,)}."""
    n_eval = eval_emb.shape[0]
    n_seeds = len(seed_Ls)
    seed_sums = np.zeros((n_seeds, max_k), dtype=np.float64)
    baseline_sums = {label: np.zeros(max_k, dtype=np.float64) for label, _ in baselines}
    for start in range(0, n_eval, query_chunk):
        end = min(start + query_chunk, n_eval)
        e_chunk, y_chunk = eval_emb[start:end], eval_lab[start:end]
        for s, L in enumerate(seed_Ls):
            seed_sums[s] += retrieval_per_query(
                train_emb, train_lab, e_chunk, y_chunk, L, max_k, metric).sum(axis=0)
        for label, L in baselines:
            baseline_sums[label] += retrieval_per_query(
                train_emb, train_lab, e_chunk, y_chunk, L, max_k, metric).sum(axis=0)
    seed_curves = (seed_sums / n_eval).astype(np.float32)
    baseline_curves = {label: (s / n_eval).astype(np.float32) for label, s in baseline_sums.items()}
    return seed_curves, baseline_curves


def _stratified_indices(y):
    return [np.flatnonzero(y == c) for c in np.unique(y)]


def _stratified_resample(class_indices, rng):
    return np.concatenate([idx[rng.integers(0, len(idx), size=len(idx))] for idx in class_indices])


def _bootstrap_replicates(seed_arrays, baseline_array, class_indices, n_bootstrap, rng):
    """Two-level class-stratified paired bootstrap for per-query scalar scores.

    seed_arrays has shape (S, N) and baseline_array has shape (N,) or is None. Within
    each replicate, learned and baseline share one query draw. Returns (learned_reps,
    delta_reps) as (n_bootstrap,) float64 arrays, with delta_reps = None when
    baseline_array is None."""
    S = seed_arrays.shape[0]
    learned_reps = np.empty(n_bootstrap, dtype=np.float64)
    delta_reps = np.empty(n_bootstrap, dtype=np.float64) if baseline_array is not None else None
    for b in range(n_bootstrap):
        seed_idx = rng.integers(0, S, size=S)
        query_idx = _stratified_resample(class_indices, rng)
        learned_vals = seed_arrays[seed_idx][:, query_idx]
        learned_mean_per_inner = learned_vals.mean(axis=1)
        learned_reps[b] = learned_mean_per_inner.mean()
        if baseline_array is not None:
            baseline_mean = baseline_array[query_idx].mean()
            delta_reps[b] = learned_reps[b] - baseline_mean
    return learned_reps, delta_reps


def _bootstrap_curve_weights(n_seeds, class_indices, n_bootstrap, rng):
    """Draw normalized multinomial bootstrap weights for one metric.

    Returns (seed_weights, query_weights) as float32 arrays of shape (n_bootstrap,
    n_seeds) and (n_bootstrap, N), where N = sum(len(idx) for idx in class_indices).
    Each row sums to 1, and every k using these weights shares the same replicates."""
    seed_weights = rng.multinomial(
        n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=n_bootstrap
    ).astype(np.float32) / n_seeds

    n_queries = sum(len(idx) for idx in class_indices)
    query_weights = np.zeros((n_bootstrap, n_queries), dtype=np.float32)
    for idx in class_indices:
        query_weights[:, idx] = rng.multinomial(
            len(idx), np.full(len(idx), 1.0 / len(idx)), size=n_bootstrap
        ).astype(np.float32) / n_queries
    return seed_weights, query_weights


def _bootstrap_curve_block(seed_arrays, baseline_arrays, seed_weights,
                           query_weights, k_indices):
    """Apply bootstrap weights to columns k_indices (0-based) of seed_arrays (S, N, K)
    and baseline_arrays [(label, (N, K)), ...].

    Returns (learned, baseline_reps): learned is (B, len(k_indices)) float64, and
    baseline_reps maps each label to a (B, len(k_indices)) array."""
    learned = np.zeros((len(seed_weights), len(k_indices)), dtype=np.float64)
    for s in range(seed_arrays.shape[0]):
        per_seed = query_weights @ seed_arrays[s][:, k_indices]
        learned += seed_weights[:, s, None] * per_seed
    baseline_reps = {
        label: query_weights @ array[:, k_indices]
        for label, array in baseline_arrays
    }
    return learned, baseline_reps


@functools.partial(jax.jit, static_argnames=("n_seeds", "block_k"))
def _curve_block_kernel(query_w, seed_w, staged, n_seeds, block_k):
    """JIT-compiled GPU kernel for one (k-block, replicate-block) of
    _bootstrap_curve_block_gpu.

    staged has shape (N, (n_seeds + n_baselines) * block_k), packing seeds first and
    baselines after so all arrays multiply query_w in one matmul. Precision.HIGHEST
    avoids TF32 rounding on GPU so matmuls use full float32 precision."""
    per = jnp.matmul(query_w, staged, precision=jax.lax.Precision.HIGHEST)
    per = per.reshape(query_w.shape[0], -1, block_k)  # (Bb, A, block_k)
    learned = jnp.einsum("bs,bsk->bk", seed_w, per[:, :n_seeds, :],
                         precision=jax.lax.Precision.HIGHEST)
    return learned, per[:, n_seeds:, :]


def _auto_block_b(n_bootstrap, n_queries, n_arrays, block_k, budget=_BOOTSTRAP_VRAM_BUDGET):
    """Choose the replicate block size for GPU curve blocks under budget bytes.

    Subtracts the fixed staged buffer from budget, then picks the largest multiple of
    256 whose float32 query-weight block, matmul product, and learned block fit in the
    remaining bytes, floored at 256 and capped at n_bootstrap."""
    staged_bytes = n_arrays * n_queries * block_k * 4
    remaining = max(budget - staged_bytes, 256 * (n_queries + n_arrays * block_k) * 4)
    per_b_bytes = 4 * (n_queries + n_arrays * block_k + block_k)  # query_w row + product row + learned row
    block_b = (remaining // per_b_bytes // 256) * 256
    return int(min(n_bootstrap, max(256, block_b)))


def _bootstrap_curve_block_gpu(seed_arrays, baseline_arrays, seed_weights_dev,
                                query_weights_dev, k_indices, block_k, block_b, timers):
    """GPU counterpart of _bootstrap_curve_block.

    seed_weights_dev and query_weights_dev must already be on the GPU so only the
    current k-block is transferred. Packs k_indices into a (N, (n_seeds + n_baselines) *
    block_k) float32 buffer, loops over replicates in blocks of block_b, and zero-pads
    short tail blocks so all blocks share one compiled kernel. Mutates timers in place
    with transfer, compile, and compute seconds (plus an internal _seen_shapes set).
    Returns (learned, baseline_reps) as float64 (cast from float32) and float32."""
    n_seeds = seed_arrays.shape[0]
    n_baselines = len(baseline_arrays)
    n_arrays = n_seeds + n_baselines
    n_queries = seed_arrays.shape[1]
    n_k = len(k_indices)
    n_bootstrap = query_weights_dev.shape[0]

    # gather into one (N, n_arrays*block_k) buffer, zero-padded past n_k on a
    # ragged tail block. each matmul output column only depends on its own input
    # column, and padding is sliced off below, so it never touches real results
    staged = np.zeros((n_queries, n_arrays * block_k), dtype=np.float32)
    for s in range(n_seeds):
        staged[:, s * block_k: s * block_k + n_k] = seed_arrays[s][:, k_indices]
    for i, (_, arr) in enumerate(baseline_arrays):
        off = (n_seeds + i) * block_k
        staged[:, off: off + n_k] = arr[:, k_indices]
    t0 = time.time()
    staged_dev = jax.device_put(staged)
    timers["transfer"] = timers.get("transfer", 0.0) + (time.time() - t0)

    learned = np.empty((n_bootstrap, n_k), dtype=np.float64)
    baseline_reps = {label: np.empty((n_bootstrap, n_k), dtype=np.float32)
                      for label, _ in baseline_arrays}
    seen_shapes = timers.setdefault("_seen_shapes", set())
    for b0 in range(0, n_bootstrap, block_b):
        b1 = min(b0 + block_b, n_bootstrap)
        bb = b1 - b0
        qw = query_weights_dev[b0:b1]
        sw = seed_weights_dev[b0:b1]
        if bb < block_b:
            pad = block_b - bb
            qw = jnp.pad(qw, ((0, pad), (0, 0)))
            sw = jnp.pad(sw, ((0, pad), (0, 0)))
        shape_key = (block_k, block_b, n_seeds, n_baselines)
        t0 = time.time()
        learned_dev, baselines_dev = _curve_block_kernel(qw, sw, staged_dev, n_seeds, block_k)
        learned_dev.block_until_ready()
        dt = time.time() - t0
        bucket = "compile" if shape_key not in seen_shapes else "compute"
        seen_shapes.add(shape_key)
        timers[bucket] = timers.get(bucket, 0.0) + dt
        learned[b0:b1] = np.asarray(learned_dev[:bb, :n_k], dtype=np.float64)
        for i, (label, _) in enumerate(baseline_arrays):
            baseline_reps[label][b0:b1] = np.asarray(baselines_dev[:bb, i, :n_k], dtype=np.float32)
    return learned, baseline_reps


def _streamed_bootstrap_reps(train_emb, train_lab, eval_emb, eval_lab, seed_Ls, baselines,
                              max_k, metric, query_chunk, seed_weights, query_weights,
                              valid_ks, backend_info):
    """Query-chunked bootstrap for retrieval curves too large to hold at once.

    Loops over query_chunk slices in the outer loop so retrieval_per_query scores each
    query once per seed and baseline, then loops over k-blocks inside via
    _bootstrap_curve_block or _bootstrap_curve_block_gpu and sums partial products.
    Cannot be used when eval_emb is train_emb (--split train), because chunking breaks
    self-exclusion in retrieval_per_query. seed_Ls and baselines [(label, L), ...] hold
    L matrices; valid_ks are 1-based. Returns (learned, baseline_reps) as float64 and
    float32 arrays of shape (n_bootstrap, len(valid_ks))."""
    n_eval = eval_emb.shape[0]
    n_bootstrap = query_weights.shape[0]
    n_seeds = len(seed_Ls)
    k_indices_full = np.asarray(valid_ks, dtype=int) - 1
    n_k = len(k_indices_full)

    backend = backend_info["backend"]
    block_k = backend_info["block_k"]
    seed_weights_dev = jax.device_put(seed_weights) if backend == "gpu" else None
    block_b = None
    if backend == "gpu":
        block_b = backend_info["block_b"] or _auto_block_b(
            n_bootstrap, query_chunk, n_seeds + len(baselines), block_k)

    learned = np.zeros((n_bootstrap, n_k), dtype=np.float64)
    baseline_reps = {label: np.zeros((n_bootstrap, n_k), dtype=np.float32) for label, _ in baselines}
    timers = {"transfer": 0.0, "compile": 0.0, "compute": 0.0}

    for start in range(0, n_eval, query_chunk):
        end = min(start + query_chunk, n_eval)
        e_chunk, y_chunk = eval_emb[start:end], eval_lab[start:end]
        seed_arrays_chunk = np.stack(
            [retrieval_per_query(train_emb, train_lab, e_chunk, y_chunk, L, max_k, metric)
             for L in seed_Ls], axis=0)
        baseline_arrays_chunk = [
            (label, retrieval_per_query(train_emb, train_lab, e_chunk, y_chunk, L, max_k, metric))
            for label, L in baselines]

        qw_chunk = query_weights[:, start:end]
        qw_chunk_dev = jax.device_put(qw_chunk) if backend == "gpu" else None

        for kb0 in range(0, n_k, block_k):
            kb1 = min(kb0 + block_k, n_k)
            k_idx = k_indices_full[kb0:kb1]
            if backend == "gpu":
                learned_part, baseline_part = _bootstrap_curve_block_gpu(
                    seed_arrays_chunk, baseline_arrays_chunk, seed_weights_dev,
                    qw_chunk_dev, k_idx, block_k, block_b, timers)
            else:
                learned_part, baseline_part = _bootstrap_curve_block(
                    seed_arrays_chunk, baseline_arrays_chunk, seed_weights, qw_chunk, k_idx)
            learned[:, kb0:kb1] += learned_part
            for label in baseline_reps:
                baseline_reps[label][:, kb0:kb1] += baseline_part[label]

    return learned, baseline_reps


def _percentile_ci(replicates, ci):
    lo, hi = 100 * (1 - ci) / 2, 100 * (1 - (1 - ci) / 2)
    return np.percentile(replicates, [lo, hi])


def _percentile_ci_block(reps_block, ci):
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    return np.quantile(reps_block, [lo, hi], axis=0)


def _colwise_std(block):
    """Return block.std(axis=0) for a (B, n_k) array, copying block.T to contiguous rows
    first so the reduction order matches a 1D per-column .std() call."""
    return np.ascontiguousarray(block.T).std(axis=1)


def _resolve_bootstrap_backend(args):
    """Resolve args.bootstrap_backend, print the chosen backend, and return a dict with
    keys backend, block_k, block_b, and device.

    'auto' uses GPU if a JAX GPU device is visible and falls back to CPU with a warning;
    'gpu' exits if no GPU is visible; 'cpu' uses NumPy."""
    gpu_devices = [d for d in jax.devices() if d.platform == "gpu"]
    backend = args.bootstrap_backend
    if backend == "gpu" and not gpu_devices:
        raise SystemExit(
            "--bootstrap_backend gpu requested but no JAX GPU device is visible "
            "(jax.devices() has no platform=='gpu' entry). Check CUDA_VISIBLE_DEVICES "
            "or pass --bootstrap_backend cpu/auto.")
    if backend == "auto":
        if gpu_devices:
            backend = "gpu"
        else:
            print("[Warning] --bootstrap_backend auto: no JAX GPU device visible; "
                  "falling back to the CPU bootstrap path (slow for dense curves).")
            backend = "cpu"
    info = dict(backend=backend, block_k=args.bootstrap_block_k,
                block_b=args.bootstrap_block_b,
                device=(gpu_devices[0] if backend == "gpu" else None))
    if backend == "gpu":
        print(f"[bootstrap] backend=gpu device={info['device']} dtype=float32 "
              f"precision=HIGHEST block_k={info['block_k']} "
              f"block_b={'auto' if info['block_b'] == 0 else info['block_b']}")
    else:
        print(f"[bootstrap] backend=cpu block_k={info['block_k']}")
    return info


def _stratified_contingency_multiplicities(class_indices, n_bootstrap, rng):
    """Draw n_bootstrap per-class bootstrap multiplicity matrices. Returns one
    (n_bootstrap, n_c) float64 array per class in class_indices."""
    return [rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=n_bootstrap).astype(np.float64)
            for idx in class_indices]


def _contingency_batch(pred, class_indices, mults, n_row):
    """Build (n_bootstrap, n_row, len(class_indices)) float64 contingency tables from
    pred (integers in 0..n_row-1) and per-class multiplicities mults. Entry [b, i, c]
    counts class-c points with pred == i in replicate b."""
    n_bootstrap = mults[0].shape[0]
    conf = np.zeros((n_bootstrap, n_row, len(class_indices)), dtype=np.float64)
    for c, idx in enumerate(class_indices):
        onehot = np.zeros((len(idx), n_row), dtype=np.float64)
        onehot[np.arange(len(idx)), pred[idx]] = 1.0
        conf[:, :, c] = mults[c] @ onehot
    return conf


def _nmi_from_contingency(conf, average_method="arithmetic"):
    """Normalized mutual information over (B, R, C) contingency tables (pred=i, true=j).

    Supports average_method in {'arithmetic', 'geometric', 'min', 'max'} (raises
    ValueError otherwise). Returns (B,) float64, matching sklearn's
    normalized_mutual_info_score when at least two true classes are present."""
    conf = np.asarray(conf, dtype=np.float64)
    n = conf.sum(axis=(1, 2))
    a = conf.sum(axis=2)          # (B,R) pred margins
    b = conf.sum(axis=1)          # (B,C) true margins
    with np.errstate(divide="ignore", invalid="ignore"):
        outer = a[:, :, None] * b[:, None, :]
        ratio = np.where(conf > 0, conf * n[:, None, None] / outer, 1.0)
        mi = np.where(conf > 0, (conf / n[:, None, None]) * np.log(ratio), 0.0).sum(axis=(1, 2))

        def ent(margin):
            p = margin / n[:, None]
            return -np.where(margin > 0, p * np.log(p), 0.0).sum(axis=1)

        h_pred, h_true = ent(a), ent(b)
        if average_method == "arithmetic":
            norm = (h_pred + h_true) / 2.0
        elif average_method == "geometric":
            norm = np.sqrt(h_pred * h_true)
        elif average_method == "min":
            norm = np.minimum(h_pred, h_true)
        elif average_method == "max":
            norm = np.maximum(h_pred, h_true)
        else:
            raise ValueError(f"unknown average_method {average_method!r}")
        nmi = np.where(norm == 0, 0.0, mi / norm)
    return np.clip(nmi, 0.0, None)  # sklearn clips tiny fp-negative mi to 0


def _ari_from_contingency(conf):
    """Adjusted Rand index over (B, R, C) contingency tables.

    Returns (B,) float64, matching sklearn.metrics.adjusted_rand_score when denom > 0
    (returns 0.0 when denom == 0)."""
    def comb2(x):
        return x * (x - 1) / 2.0
    n = conf.sum(axis=(1, 2))
    sum_comb_c = comb2(conf).sum(axis=(1, 2))
    sum_comb_a = comb2(conf.sum(axis=2)).sum(axis=1)
    sum_comb_b = comb2(conf.sum(axis=1)).sum(axis=1)
    expected = sum_comb_a * sum_comb_b / comb2(n)
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    return np.where(denom == 0, 0.0, (sum_comb_c - expected) / denom)


def _macro_f1_from_contingency(conf):
    """Macro-F1 over aligned (B, K, K) confusion matrices (pred=i, true=j). Returns (B,)
    float64, with 0.0 for classes that have zero predicted and true count."""
    K = conf.shape[1]
    tp = conf[:, np.arange(K), np.arange(K)]
    denom = conf.sum(axis=2) + conf.sum(axis=1)   # pred totals + true totals, per class
    return np.where(denom == 0, 0.0, 2 * tp / denom).mean(axis=1)


def _cluster_acc_from_contingency(conf, perms):
    """Cluster accuracy over (B, K, K) contingency tables, maximizing over permutations
    perms of shape (P, K) (where p[i] is the class assigned to cluster i).

    Passing all K! permutations gives exact per-replicate Hungarian matching (K <= 8);
    passing one (1, K) permutation freezes the match (K > 8). Returns (B,) float64."""
    K = conf.shape[1]
    n = conf.sum(axis=(1, 2))
    idx = np.arange(K)
    traces = np.stack([conf[:, idx, p].sum(axis=1) for p in perms], axis=1)
    return traces.max(axis=1) / n


def _contingency_bootstrap_reps(args, class_indices, seed_preds, baselines, stat_for_pred, rng):
    """Vectorized bootstrap replicates for metrics computed from contingency tables.

    Draws shared per-class multiplicities and seed indices once from rng for all
    args.n_bootstrap replicates. Takes seed_preds (S, N) and [(label, pred), ...] in
    baselines, with integer entries in 0..args.n_classes-1. stat_for_pred(pred) returns
    a callable mapping a contingency batch to (B,) scores (takes pred so cluster_acc can
    freeze a permutation per array when K > 8). Returns (learned_reps, baseline_reps),
    where baseline_reps is [(label, array), ...]."""
    S = seed_preds.shape[0]
    n_bootstrap = args.n_bootstrap
    n_row = args.n_classes
    mults = _stratified_contingency_multiplicities(class_indices, n_bootstrap, rng)
    seed_idx_all = rng.integers(0, S, size=(n_bootstrap, S))  # one shared draw per replicate

    stat_per_seed = np.empty((S, n_bootstrap), dtype=np.float64)
    for s in range(S):
        conf_s = _contingency_batch(seed_preds[s], class_indices, mults, n_row)
        stat_per_seed[s] = stat_for_pred(seed_preds[s])(conf_s)
    learned_reps = stat_per_seed[seed_idx_all, np.arange(n_bootstrap)[:, None]].mean(axis=1)

    baseline_reps = []
    for label, pred_b in baselines:
        conf_b = _contingency_batch(pred_b, class_indices, mults, n_row)
        baseline_reps.append((label, stat_for_pred(pred_b)(conf_b)))
    return learned_reps, baseline_reps


def _cluster_acc_stat(pred, y, n_clusters, return_perm=False):
    """Hungarian-matched cluster accuracy for integer labels pred and y in
    0..n_clusters-1. With return_perm=True, returns (acc, perm), where perm[i] is the
    class matched to cluster i."""
    conf = np.bincount(pred * n_clusters + y,
                        minlength=n_clusters * n_clusters).reshape(n_clusters, n_clusters)
    rows, cols = linear_sum_assignment(-conf)  # negate bc it minimizes, we want max matching
    acc = conf[rows, cols].sum() / len(y)
    if return_perm:
        perm = np.empty(n_clusters, dtype=int)
        perm[rows] = cols   # perm[i] = class matched to cluster i
        return acc, perm
    return acc


def _clustering_metrics(emb, labels, L, n_clusters, seed=0):
    """Run k-means (k = n_clusters, n_init=10, random_state=seed) on Z = emb @ L.T and
    score against labels.

    Pins BLAS/OpenMP to one thread for determinism. Returns (metrics_dict, pred), where
    metrics_dict has keys cluster_acc, nmi (arithmetic), and ari, and pred is (N,)."""
    # random_state alone isn't reproducible: Lloyd loop and the Z matmul use
    # multithreaded BLAS/OpenMP, and cross-thread reduction order isn't fixed by a
    # seed, so under CPU contention points near a cluster boundary can flip between
    # runs. pin to one thread for this call only (cheap, N x n_classes)
    with threadpoolctl.threadpool_limits(limits=1):
        Z = np.asarray(emb) @ np.asarray(L).T
        y = np.asarray(labels)
        pred = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(Z)
    metrics = dict(cluster_acc=float(_cluster_acc_stat(pred, y, n_clusters)),
                   nmi=float(normalized_mutual_info_score(y, pred)),
                   ari=float(adjusted_rand_score(y, pred)))
    return metrics, pred


def _logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L, n_classes,
                   max_iter=100000, tol=1e-4):
    """Fit an L2-penalized multinomial logistic regression probe on Z = X @ L.T (train)
    and score on eval.

    Rescales Z by the train RMS row norm first because L2 regularization is not scale
    invariant. Uses l2reg = 1 / n_train (matching sklearn's C=1) and L-BFGS up to
    max_iter iterations (warns if unconverged). Returns (accuracy, macro_f1, pred)."""
    Ztr = np.asarray(train_emb) @ np.asarray(L).T
    Zev = np.asarray(eval_emb) @ np.asarray(L).T
    ytr = np.asarray(train_lab)
    yev = np.asarray(eval_lab)

    scale = np.sqrt(np.mean(np.sum(Ztr ** 2, axis=1)))
    scale = max(float(scale), 1e-12)  # collapsed L
    Ztr = jnp.asarray(Ztr / scale, dtype=jnp.float32)
    Zev = jnp.asarray(Zev / scale, dtype=jnp.float32)
    ytr_j = jnp.asarray(ytr, dtype=jnp.int32)

    d_out = Ztr.shape[1]
    params0 = (jnp.zeros((d_out, n_classes), dtype=jnp.float32),
               jnp.zeros(n_classes, dtype=jnp.float32))
    solver = LBFGS(fun=l2_multiclass_logreg_with_intercept, maxiter=max_iter, tol=tol)
    res = solver.run(params0, l2reg=1.0 / len(ytr), data=(Ztr, ytr_j))
    if int(res.state.iter_num) >= max_iter:
        print(f"  [Warning] logreg probe hit maxiter={max_iter} without converging.")
    W, b = res.params

    pred = np.asarray(jnp.argmax(Zev @ W + b, axis=1))
    acc = float((pred == yev).mean())
    macro_f1 = float(f1_score(yev, pred, average="macro"))
    return acc, macro_f1, pred


def _bootstrap_knn_best_k(model, args, eval_lab, learned_pq_stack, learned_curve, baselines):
    """Paired bootstrap at each method's own best k (smallest k on ties), written to
    {args.out_dir}/{model}_knn_best_bootstrap_ci.csv.

    learned_pq_stack has shape (S, N, K), learned_curve is (K,), and baselines is
    [(label, pq_or_None, paired), ...] with None entries skipped. Holds each method's
    best k fixed across replicates and seeds the RNG with args.bootstrap_seed + 1 (while
    recording args.bootstrap_seed). When paired is False (full when d_out < d_in), the
    baseline row still gets a CI, while the delta row leaves ci_lower/ci_upper blank."""
    rng = np.random.default_rng(args.bootstrap_seed + 1)
    class_indices = _stratified_indices(eval_lab)
    S = learned_pq_stack.shape[0]
    seed_w, query_w = _bootstrap_curve_weights(S, class_indices, args.n_bootstrap, rng)

    k_l = int(np.argmax(learned_curve)) + 1
    learned_col = learned_pq_stack[:, :, k_l - 1]              # (S, N)
    learned_point = float(learned_curve[k_l - 1])
    # per-seed query means, then seed average -- same weighting as the curve itself
    learned_reps = ((query_w @ learned_col.T) * seed_w).sum(axis=1)
    lo, hi = _percentile_ci(learned_reps, args.ci)

    common = dict(model=model, metric="knn_best", k_learned=k_l, n_seeds=S,
                  n_bootstrap=args.n_bootstrap, bootstrap_seed=args.bootstrap_seed,
                  ci_level=args.ci)
    rows = [dict(common, baseline="", k_baseline="", quantity="learned",
                 point_estimate=learned_point, ci_lower=float(lo), ci_upper=float(hi))]
    print(f"  [bootstrap knn best] learned k={k_l}: {learned_point:.4f}  "
          f"CI[{args.ci:.0%}]=({lo:.4f}, {hi:.4f})")

    for label, pq, paired in baselines:
        if pq is None:
            continue
        k_b = int(np.argmax(pq.mean(axis=0))) + 1
        base_col = pq[:, k_b - 1].astype(np.float64)
        base_point = float(base_col.mean())
        base_reps = query_w @ base_col
        blo, bhi = _percentile_ci(base_reps, args.ci)
        rows.append(dict(common, baseline=label, k_baseline=k_b, quantity="baseline",
                         point_estimate=base_point, ci_lower=float(blo), ci_upper=float(bhi)))
        print(f"  [bootstrap knn best] {label} k={k_b}: {base_point:.4f}  "
              f"CI[{args.ci:.0%}]=({blo:.4f}, {bhi:.4f})")

        delta_point = learned_point - base_point
        if paired:
            dlo, dhi = _percentile_ci(learned_reps - base_reps, args.ci)
            dlo, dhi = float(dlo), float(dhi)
        else:
            dlo = dhi = ""
        rows.append(dict(common, baseline=label, k_baseline=k_b, quantity="delta",
                         point_estimate=delta_point, ci_lower=dlo, ci_upper=dhi))
        ci_txt = f"CI[{args.ci:.0%}]=({dlo:+.4f}, {dhi:+.4f})" if paired else "(no CI: cross-dimension)"
        print(f"  [bootstrap knn best] delta_{label} (k={k_l} vs {k_b}): {delta_point:+.4f}  {ci_txt}")

    out_path = os.path.join(args.out_dir, f"{model}_knn_best_bootstrap_ci.csv")
    fields = ["model", "metric", "k_learned", "baseline", "k_baseline", "quantity",
              "point_estimate", "ci_lower", "ci_upper", "n_seeds", "n_bootstrap",
              "bootstrap_seed", "ci_level"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Wrote {out_path}")


def _bootstrap_all_ci(model, args, eval_lab, linear_metrics, contingency_metrics,
                       backend_info):
    """Compute paired two-level bootstrap CIs (and sup-t bands for curve deltas) and
    write {args.out_dir}/{model}_bootstrap_ci.csv.

    Metrics draw from one shared RNG seeded with args.bootstrap_seed in dict order:
    first linear_metrics, then contingency_metrics. Both dicts map metric_name to a spec
    with optional baseline keys full, pca, lmnn, lda (None or omitted to exclude).

    linear_metrics entries require has_k (bool) and take one of three forms:
      - has_k=True, kind="materialized" (default): pq_stack (S, N, max_k) and baseline
        arrays (N, max_k). Bootstrapped in k-blocks via _bootstrap_curve_block or
        _bootstrap_curve_block_gpu (selected by backend_info from
        _resolve_bootstrap_backend).
      - has_k=True, kind="streamed": train_emb, train_lab, eval_emb, eval_lab, seed_Ls
        (list of L matrices), baseline L matrices, max_k, metric ("precision" or "map"),
        learned_curve (max_k,), and baseline_curves ({label: (max_k,)}). Bootstrapped
        via _streamed_bootstrap_reps using the precomputed point-estimate curves.
      - has_k=False: pq_stack (S, N) and baseline arrays (N,) for scalar per-query
        averages (e.g. probe_acc), bootstrapped with k="" via _bootstrap_replicates
        (called once for learned and once per baseline on the shared RNG).

    contingency_metrics entries hold seed_preds (S, N), baseline prediction arrays (N,),
    point_stat_fn(pred, y), and stat_for_pred(pred) (see _contingency_bootstrap_reps).
    Bootstrapped with k="" on the shared RNG, except metric_name == "nmi" when
    args.nmi_bootstrap == "own" (default "shared" if unset), which uses a fresh RNG
    seeded with args.bootstrap_seed."""
    t_bootstrap_start = time.time()
    rng = np.random.default_rng(args.bootstrap_seed)
    class_indices = _stratified_indices(eval_lab)
    rows = []

    def _emit(metric_name, k, n_seeds, learned_point, learned_reps, deltas):
        lo, hi = _percentile_ci(learned_reps, args.ci)
        rows.append(dict(
            model=model, metric=metric_name, k=k, quantity="learned",
            point_estimate=learned_point, ci_lower=float(lo), ci_upper=float(hi),
            n_seeds=n_seeds, n_bootstrap=args.n_bootstrap,
            bootstrap_seed=args.bootstrap_seed, ci_level=args.ci,
            c_simul="", simul_ci_lower="", simul_ci_upper="",
        ))
        tag = metric_name + (f" k={k}" if k != "" else "")
        print(f"  [bootstrap {tag}] learned:     {learned_point:.4f}  "
              f"CI[{args.ci:.0%}]=({lo:.4f}, {hi:.4f})")
        delta_rows = {}
        for label, delta_point, delta_reps in deltas:
            lo, hi = _percentile_ci(delta_reps, args.ci)
            row = dict(
                model=model, metric=metric_name, k=k, quantity=f"delta_{label}",
                point_estimate=delta_point, ci_lower=float(lo), ci_upper=float(hi),
                n_seeds=n_seeds, n_bootstrap=args.n_bootstrap,
                bootstrap_seed=args.bootstrap_seed, ci_level=args.ci,
                c_simul="", simul_ci_lower="", simul_ci_upper="",
            )
            rows.append(row)
            delta_rows[label] = row
            print(f"  [bootstrap {tag}] delta_{label:<5s}: {delta_point:+.4f}  "
                  f"CI[{args.ci:.0%}]=({lo:+.4f}, {hi:+.4f})")
        return delta_rows

    def _baselines(d):
        out = []
        if d.get("full") is not None:
            out.append(("full", d["full"]))
        if d.get("pca") is not None:
            out.append(("pca", d["pca"]))
        if d.get("lmnn") is not None:
            out.append(("lmnn", d["lmnn"]))
        if d.get("lda") is not None:
            out.append(("lda", d["lda"]))
        return out

    for metric_name, d in linear_metrics.items():
        has_k = d["has_k"]
        kind = d.get("kind", "materialized")
        baselines = _baselines(d)

        if has_k and kind == "streamed":
            # query-chunked version of the materialized branch below, for when
            # (S, N, max_k) is too big (precision/map at dbpedia scale). stays in this
            # loop, in dict order, bc _bootstrap_curve_weights draws every metric from
            # one shared rng stream -- a separate later pass would change which draw
            # each metric gets vs the all-materialized path
            n_seeds = len(d["seed_Ls"])
            max_k = d["max_k"]
            requested_ks = (list(range(1, max_k + 1)) if args.bootstrap_k is None
                            else args.bootstrap_k)
            valid_ks = []
            for k in requested_ks:
                if k > max_k:
                    print(f"  [Warning] --bootstrap_k {k} exceeds {metric_name}'s "
                          f"max_k={max_k}; skipping.")
                else:
                    valid_ks.append(k)
            if not valid_ks:
                continue
            k_indices = np.asarray(valid_ks, dtype=int) - 1

            t0 = time.time()
            seed_weights, query_weights = _bootstrap_curve_weights(
                n_seeds, class_indices, args.n_bootstrap, rng)
            dt_weights = time.time() - t0

            # no k-blocking here: _streamed_bootstrap_reps blocks internally (query
            # chunks outer, k-blocks inner, just for VRAM) and returns the full
            # (n_bootstrap, len(valid_ks)) result, small enough (few GB max) for the
            # CI/sup-t arithmetic below in one go
            t0 = time.time()
            learned_reps_full, baseline_reps_full = _streamed_bootstrap_reps(
                d["train_emb"], d["train_lab"], d["eval_emb"], d["eval_lab"], d["seed_Ls"],
                baselines, max_k, d["metric"], args.eval_query_chunk, seed_weights,
                query_weights, valid_ks, backend_info)
            dt_metric = time.time() - t0

            learned_points = d["learned_curve"][k_indices]
            learned_los, learned_his = _percentile_ci_block(learned_reps_full, args.ci)

            simul_accum, baseline_stats, simul_rows = {}, {}, {lab: [] for lab, _ in baselines}
            for lab, _ in baselines:
                baseline_points = d["baseline_curves"][lab][k_indices]
                delta_block = learned_reps_full - baseline_reps_full[lab]
                delta_points = learned_points - baseline_points
                delta_los, delta_his = _percentile_ci_block(delta_block, args.ci)
                ses = _colwise_std(delta_block)
                safe_ses = np.where(ses >= _SIMUL_SE_FLOOR, ses, np.inf)
                ratios = np.abs(delta_block - delta_points[None, :]) / safe_ses[None, :]
                simul_accum[lab] = ratios.max(axis=1)
                baseline_stats[lab] = (delta_points, delta_los, delta_his, ses)

            verbose = args.bootstrap_k is not None
            for j, k in enumerate(valid_ks):
                learned_point = float(learned_points[j])
                rows.append(dict(
                    model=model, metric=metric_name, k=k, quantity="learned",
                    point_estimate=learned_point, ci_lower=float(learned_los[j]),
                    ci_upper=float(learned_his[j]), n_seeds=n_seeds,
                    n_bootstrap=args.n_bootstrap, bootstrap_seed=args.bootstrap_seed,
                    ci_level=args.ci, c_simul="", simul_ci_lower="", simul_ci_upper="",
                ))
                if verbose:
                    print(f"  [bootstrap {metric_name} k={k}] learned:     "
                          f"{learned_point:.4f}  CI[{args.ci:.0%}]="
                          f"({learned_los[j]:.4f}, {learned_his[j]:.4f})")
                for lab, _ in baselines:
                    delta_points, delta_los, delta_his, _ = baseline_stats[lab]
                    point_est = float(delta_points[j])
                    row = dict(
                        model=model, metric=metric_name, k=k, quantity=f"delta_{lab}",
                        point_estimate=point_est, ci_lower=float(delta_los[j]),
                        ci_upper=float(delta_his[j]), n_seeds=n_seeds,
                        n_bootstrap=args.n_bootstrap, bootstrap_seed=args.bootstrap_seed,
                        ci_level=args.ci, c_simul="", simul_ci_lower="", simul_ci_upper="",
                    )
                    rows.append(row)
                    simul_rows[lab].append(row)
                    if verbose:
                        print(f"  [bootstrap {metric_name} k={k}] delta_{lab:<5s}: "
                              f"{point_est:+.4f}  CI[{args.ci:.0%}]="
                              f"({delta_los[j]:+.4f}, {delta_his[j]:+.4f})")

            for lab, _ in baselines:
                c = float(np.quantile(simul_accum[lab], args.ci))
                delta_points, _, _, ses = baseline_stats[lab]
                for j, row in enumerate(simul_rows[lab]):
                    row["c_simul"] = c
                    row["simul_ci_lower"] = delta_points[j] - c * ses[j]
                    row["simul_ci_upper"] = delta_points[j] + c * ses[j]

            if not verbose:
                print(f"  [bootstrap {metric_name}] {len(valid_ks)} k x {args.n_bootstrap} reps "
                      f"x ({n_seeds} seeds + {len(baselines)} baselines) [streamed] | "
                      f"weights {dt_weights:.1f}s | total {dt_weights + dt_metric:.1f}s")
            continue

        pq_stack = d["pq_stack"]
        n_seeds = pq_stack.shape[0]
        if has_k:
            requested_ks = (list(range(1, pq_stack.shape[-1] + 1))
                            if args.bootstrap_k is None else args.bootstrap_k)
            valid_ks = []
            for k in requested_ks:
                if k > pq_stack.shape[-1]:
                    print(f"  [Warning] --bootstrap_k {k} exceeds {metric_name}'s "
                          f"max_k={pq_stack.shape[-1]}; skipping.")
                else:
                    valid_ks.append(k)
            if not valid_ks:
                continue

            # one seed/query resample design for the whole curve; columns in blocks
            # so B x max_k never sits in memory
            t0 = time.time()
            seed_weights, query_weights = _bootstrap_curve_weights(
                n_seeds, class_indices, args.n_bootstrap, rng)
            dt_weights = time.time() - t0

            # sup-t simultaneous band: one running (B,) max per baseline, built in the
            # same block pass as the pointwise CIs (no (B, max_k) array, no second draw)
            simul_accum = {lab: np.zeros(args.n_bootstrap) for lab, _ in baselines}
            simul_se = {lab: [] for lab, _ in baselines}
            simul_point = {lab: [] for lab, _ in baselines}
            simul_rows = {lab: [] for lab, _ in baselines}

            backend = backend_info["backend"]
            block_k = backend_info["block_k"]
            # dense default curve: one log line per metric. explicit --bootstrap_k
            # subsets are small, so those print per k
            verbose = args.bootstrap_k is not None
            metric_timers = {"transfer": 0.0, "compile": 0.0, "compute": 0.0}
            query_weights_dev = seed_weights_dev = block_b = None
            if backend == "gpu":
                block_b = backend_info["block_b"] or _auto_block_b(
                    args.n_bootstrap, query_weights.shape[1], n_seeds + len(baselines), block_k)
                t0 = time.time()
                query_weights_dev = jax.device_put(query_weights)
                seed_weights_dev = jax.device_put(seed_weights)
                metric_timers["transfer"] += time.time() - t0

            t_metric = time.time()
            for start in range(0, len(valid_ks), block_k):
                block_ks = valid_ks[start:start + block_k]
                k_indices = np.asarray(block_ks, dtype=int) - 1
                if backend == "gpu":
                    learned_reps_block, baseline_reps = _bootstrap_curve_block_gpu(
                        pq_stack, baselines, seed_weights_dev, query_weights_dev,
                        k_indices, block_k, block_b, metric_timers)
                else:
                    learned_reps_block, baseline_reps = _bootstrap_curve_block(
                        pq_stack, baselines, seed_weights, query_weights, k_indices)
                learned_points = pq_stack[:, :, k_indices].mean(axis=(0, 1))

                # vectorized per block, not per k; still bit-identical to per-column
                # results (see _percentile_ci_block/_colwise_std)
                learned_los, learned_his = _percentile_ci_block(learned_reps_block, args.ci)
                baseline_stats = {}
                for lab, arr in baselines:
                    baseline_points = arr[:, k_indices].mean(axis=0)
                    delta_block = learned_reps_block - baseline_reps[lab]
                    delta_points = learned_points - baseline_points
                    delta_los, delta_his = _percentile_ci_block(delta_block, args.ci)
                    ses = _colwise_std(delta_block)
                    # near-zero-spread columns divide by inf -> ratio 0, so they never
                    # own the running max (effectively skipped)
                    safe_ses = np.where(ses >= _SIMUL_SE_FLOOR, ses, np.inf)
                    ratios = np.abs(delta_block - delta_points[None, :]) / safe_ses[None, :]
                    np.maximum(simul_accum[lab], ratios.max(axis=1), out=simul_accum[lab])
                    simul_se[lab].extend(ses.tolist())  # actual se, not the floor
                    simul_point[lab].extend(delta_points.tolist())
                    baseline_stats[lab] = (delta_points, delta_los, delta_his)

                for j, k in enumerate(block_ks):
                    learned_point = float(learned_points[j])
                    rows.append(dict(
                        model=model, metric=metric_name, k=k, quantity="learned",
                        point_estimate=learned_point, ci_lower=float(learned_los[j]),
                        ci_upper=float(learned_his[j]), n_seeds=n_seeds,
                        n_bootstrap=args.n_bootstrap, bootstrap_seed=args.bootstrap_seed,
                        ci_level=args.ci, c_simul="", simul_ci_lower="", simul_ci_upper="",
                    ))
                    if verbose:
                        print(f"  [bootstrap {metric_name} k={k}] learned:     "
                              f"{learned_point:.4f}  CI[{args.ci:.0%}]="
                              f"({learned_los[j]:.4f}, {learned_his[j]:.4f})")
                    for lab, _ in baselines:
                        delta_points, delta_los, delta_his = baseline_stats[lab]
                        point_est = float(delta_points[j])
                        row = dict(
                            model=model, metric=metric_name, k=k, quantity=f"delta_{lab}",
                            point_estimate=point_est, ci_lower=float(delta_los[j]),
                            ci_upper=float(delta_his[j]), n_seeds=n_seeds,
                            n_bootstrap=args.n_bootstrap, bootstrap_seed=args.bootstrap_seed,
                            ci_level=args.ci, c_simul="", simul_ci_lower="", simul_ci_upper="",
                        )
                        rows.append(row)
                        simul_rows[lab].append(row)
                        if verbose:
                            print(f"  [bootstrap {metric_name} k={k}] delta_{lab:<5s}: "
                                  f"{point_est:+.4f}  CI[{args.ci:.0%}]="
                                  f"({delta_los[j]:+.4f}, {delta_his[j]:+.4f})")

            # accumulator holds |deviations|, so the args.ci quantile is already the
            # two-sided critical value -- no (1+ci)/2 here
            for lab, _ in baselines:
                c = float(np.quantile(simul_accum[lab], args.ci))
                for row, se, point_est in zip(simul_rows[lab], simul_se[lab], simul_point[lab]):
                    row["c_simul"] = c
                    row["simul_ci_lower"] = point_est - c * se
                    row["simul_ci_upper"] = point_est + c * se

            dt_metric = time.time() - t_metric
            if not verbose:
                extra = (f" | transfer {metric_timers['transfer']:.1f}s  "
                         f"compile {metric_timers['compile']:.1f}s  "
                         f"compute {metric_timers['compute']:.1f}s" if backend == "gpu" else "")
                print(f"  [bootstrap {metric_name}] {len(valid_ks)} k x {args.n_bootstrap} reps "
                      f"x ({n_seeds} seeds + {len(baselines)} baselines) | "
                      f"weights {dt_weights:.1f}s{extra} | total {dt_weights + dt_metric:.1f}s")
        else:
            seed_arrays = pq_stack.astype(np.float64)
            learned_point = float(seed_arrays.mean())
            learned_reps, _ = _bootstrap_replicates(
                seed_arrays, None, class_indices, args.n_bootstrap, rng)
            deltas = []
            for lab, arr in baselines:
                arr = arr.astype(np.float64)
                delta_point = learned_point - float(arr.mean())
                _, delta_reps = _bootstrap_replicates(
                    seed_arrays, arr, class_indices, args.n_bootstrap, rng)
                deltas.append((lab, delta_point, delta_reps))
            _emit(metric_name, "", n_seeds, learned_point, learned_reps, deltas)

    for metric_name, d in contingency_metrics.items():
        seed_preds = d["seed_preds"]
        point_stat_fn = d["point_stat_fn"]
        stat_for_pred = d["stat_for_pred"]
        n_seeds = seed_preds.shape[0]
        baselines = _baselines(d)
        learned_point = float(np.mean([point_stat_fn(seed_preds[s], eval_lab)
                                        for s in range(n_seeds)]))
        metric_rng = rng
        if metric_name == "nmi" and getattr(args, "nmi_bootstrap", "shared") == "own":
            metric_rng = np.random.default_rng(args.bootstrap_seed)
        learned_reps, baseline_reps = _contingency_bootstrap_reps(
            args, class_indices, seed_preds, baselines, stat_for_pred, metric_rng)
        baseline_reps_by_label = dict(baseline_reps)
        deltas = []
        for lab, pred in baselines:
            delta_point = learned_point - point_stat_fn(pred, eval_lab)
            deltas.append((lab, delta_point, learned_reps - baseline_reps_by_label[lab]))
        _emit(metric_name, "", n_seeds, learned_point, learned_reps, deltas)

    out_path = os.path.join(args.out_dir, f"{model}_bootstrap_ci.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Wrote {out_path}")
    print(f"  [bootstrap] total: {format_duration(time.time() - t_bootstrap_start)}")


def _process_model(model, args, summary_rows, backend_info=None):
    dir_name, _ = MODEL_REGISTRY[model]
    base = f"embeddings/{args.dataset}/{dir_name}"
    train_path = f"{base}/train.npz"
    eval_path = f"{base}/{args.split}.npz"

    seed_paths = _find_seed_paths(args.metrics_dir, model)
    if not seed_paths:
        print(f"\n[Warning] No {model}_seed*.npy found under {args.metrics_dir}; skipping.")
        return

    print(f"\n{'=' * 72}\n  MODEL  {model}  ({len(seed_paths)} seeds)\n{'=' * 72}")

    print(f"  Loading train: {train_path}")
    train_emb, train_lab, _ = load_subset_pooled(
        train_path, n_per_class=None, n_classes=args.n_classes)

    if args.split == "train":
        eval_emb, eval_lab = train_emb, train_lab
    else:
        print(f"  Loading {args.split}: {eval_path}")
        eval_emb, eval_lab, _ = load_subset_pooled(
            eval_path, n_per_class=None, n_classes=args.n_classes)

    # per-model copy so the resolved max-k values don't leak into the next model
    args = copy.copy(args)
    train_cls_min = _min_class_count(train_lab, args.n_classes)
    # within-split is self-excluded, so a query has per-class-size - 1 same-class neighbours
    eval_cls_min = _min_class_count(eval_lab, args.n_classes) - 1
    if args.precision_max_k is None:
        args.precision_max_k = train_cls_min
    if args.map_max_k is None:
        args.map_max_k = train_cls_min
    if args.precision_max_k_within_split is None:
        args.precision_max_k_within_split = eval_cls_min
    if args.map_max_k_within_split is None:
        args.map_max_k_within_split = eval_cls_min
    print(f"  max_k: precision={args.precision_max_k} map={args.map_max_k} "
          f"precision_within_split={args.precision_max_k_within_split} "
          f"map_within_split={args.map_max_k_within_split}")

    L0 = np.load(seed_paths[0])
    d_out, d_in = L0.shape
    print(f"  L shape: {L0.shape}  (d_out={d_out}, d_in={d_in})")

    # identity always gets a point estimate, but at d_out < d_in it's a cross-dimension
    # comparison and a CI on that delta would overstate things, so no delta_full CI.
    # pca/lmnn are fit at d_out and stay bootstrapped
    bootstrap_full = (d_out == d_in)
    L_full = jnp.eye(d_in, dtype=jnp.float32)
    L_pca = pca_projection(train_emb, d_out) if d_out < d_in else None
    if L_pca is None:
        print("  (d_out == d_in: no PCA baseline)")
    L_lmnn = (jnp.asarray(np.load(
        f"baselines/lmnn/lmnn_{args.dataset}_{model}_rank{args.lmnn_rank}.npy"),
        dtype=jnp.float32) if args.eval_LMNN else None)
    L_lda = (jnp.asarray(np.load(
        f"baselines/lda/lda_{args.dataset}_{model}_rank{args.n_classes - 1}.npy"),
        dtype=jnp.float32) if args.eval_LDA else None)

    # eval->training precision/map are the big curves at dbpedia scale (n_eval * max_k
    # is tens of GB per seed/baseline), so they're streamed by query chunk
    # (_streamed_curve_sums/_streamed_bootstrap_reps, after the per-seed loop) whenever
    # train_emb and eval_emb are different arrays. --split train is the exception:
    # chunking queries would break retrieval_per_query's identity-based self-exclusion
    # (train_emb is test_emb), so that case stays materialized
    can_stream = eval_emb is not train_emb

    # (N, k) per-query arrays are kept for the bootstrap, curves are their means.
    # precision and MAP are each reported two ways: test->training (queries against the
    # train pool) and test-to-test within-split (queries against the test set itself, self
    # excluded, matching the training scripts). *_within_split_* are the within-split curves.
    knn_full_pq = knn_correct_per_query(train_emb, train_lab, eval_emb, eval_lab, L_full, args.knn_max_k, n_classes=args.n_classes)
    prec_full_pq = map_full_pq = prec_full_curve = map_full_curve = None
    if not can_stream:
        prec_full_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_full, args.precision_max_k, "precision")
        prec_full_curve = prec_full_pq.mean(axis=0)
        map_full_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_full, args.map_max_k, "map")
        map_full_curve = map_full_pq.mean(axis=0)
    prec_full_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_full, args.precision_max_k_within_split, "precision")
    map_full_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_full, args.map_max_k_within_split, "map")
    map_full_within_split_curve = map_full_within_split_pq.mean(axis=0)
    clust_full, clust_full_pred = _clustering_metrics(eval_emb, eval_lab, L_full, n_clusters=args.n_classes)
    probe_full = _logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L_full, args.n_classes, max_iter=args.probe_max_iter)

    knn_pca_pq = prec_pca_pq = prec_pca_within_split_pq = map_pca_pq = map_pca_curve = None
    map_pca_within_split_pq = map_pca_within_split_curve = prec_pca_curve = None
    clust_pca = clust_pca_pred = probe_pca = None
    if L_pca is not None:
        knn_pca_pq = knn_correct_per_query(train_emb, train_lab, eval_emb, eval_lab, L_pca, args.knn_max_k, n_classes=args.n_classes)
        if not can_stream:
            prec_pca_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_pca, args.precision_max_k, "precision")
            prec_pca_curve = prec_pca_pq.mean(axis=0)
            map_pca_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_pca, args.map_max_k, "map")
            map_pca_curve = map_pca_pq.mean(axis=0)
        prec_pca_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_pca, args.precision_max_k_within_split, "precision")
        map_pca_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_pca, args.map_max_k_within_split, "map")
        map_pca_within_split_curve = map_pca_within_split_pq.mean(axis=0)
        clust_pca, clust_pca_pred = _clustering_metrics(eval_emb, eval_lab, L_pca, n_clusters=args.n_classes)
        probe_pca = _logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L_pca, args.n_classes, max_iter=args.probe_max_iter)

    knn_lmnn_pq = prec_lmnn_pq = prec_lmnn_within_split_pq = map_lmnn_pq = map_lmnn_curve = None
    map_lmnn_within_split_pq = map_lmnn_within_split_curve = prec_lmnn_curve = None
    clust_lmnn = clust_lmnn_pred = probe_lmnn = None
    if L_lmnn is not None:
        knn_lmnn_pq = knn_correct_per_query(train_emb, train_lab, eval_emb, eval_lab, L_lmnn, args.knn_max_k, n_classes=args.n_classes)
        if not can_stream:
            prec_lmnn_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_lmnn, args.precision_max_k, "precision")
            prec_lmnn_curve = prec_lmnn_pq.mean(axis=0)
            map_lmnn_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_lmnn, args.map_max_k, "map")
            map_lmnn_curve = map_lmnn_pq.mean(axis=0)
        prec_lmnn_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_lmnn, args.precision_max_k_within_split, "precision")
        map_lmnn_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_lmnn, args.map_max_k_within_split, "map")
        map_lmnn_within_split_curve = map_lmnn_within_split_pq.mean(axis=0)
        clust_lmnn, clust_lmnn_pred = _clustering_metrics(eval_emb, eval_lab, L_lmnn, n_clusters=args.n_classes)
        probe_lmnn = _logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L_lmnn, args.n_classes, max_iter=args.probe_max_iter)

    knn_lda_pq = prec_lda_pq = prec_lda_within_split_pq = map_lda_pq = map_lda_curve = None
    map_lda_within_split_pq = map_lda_within_split_curve = prec_lda_curve = None
    clust_lda = clust_lda_pred = probe_lda = None
    if L_lda is not None:
        knn_lda_pq = knn_correct_per_query(train_emb, train_lab, eval_emb, eval_lab, L_lda, args.knn_max_k, n_classes=args.n_classes)
        if not can_stream:
            prec_lda_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_lda, args.precision_max_k, "precision")
            prec_lda_curve = prec_lda_pq.mean(axis=0)
            map_lda_pq = retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L_lda, args.map_max_k, "map")
            map_lda_curve = map_lda_pq.mean(axis=0)
        prec_lda_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_lda, args.precision_max_k_within_split, "precision")
        map_lda_within_split_pq = retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L_lda, args.map_max_k_within_split, "map")
        map_lda_within_split_curve = map_lda_within_split_pq.mean(axis=0)
        clust_lda, clust_lda_pred = _clustering_metrics(eval_emb, eval_lab, L_lda, n_clusters=args.n_classes)
        probe_lda = _logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L_lda, args.n_classes, max_iter=args.probe_max_iter)

    # preallocated and filled per seed (not a list np.stack'd later) so only one
    # seed's (N, max_k) temp is alive at a time -- at dbpedia N/max_k, every seed's
    # arrays plus a stacked copy is tens of GB. sized for len(seed_paths), sliced to
    # n_valid below if a seed is skipped for shape mismatch (means a broken metrics
    # dir). precision/map skipped here when can_stream; _streamed_curve_sums does
    # them after the loop from seed_L_list
    n_seed_paths = len(seed_paths)
    n_eval = eval_emb.shape[0]
    knn_pq_stack = np.empty((n_seed_paths, n_eval, args.knn_max_k), dtype=np.float32)
    if not can_stream:
        prec_pq_stack = np.empty((n_seed_paths, n_eval, args.precision_max_k), dtype=np.float32)
        map_pq_stack = np.empty((n_seed_paths, n_eval, args.map_max_k), dtype=np.float32)
    prec_within_split_pq_stack = np.empty(
        (n_seed_paths, n_eval, args.precision_max_k_within_split), dtype=np.float32)
    map_within_split_pq_stack = np.empty(
        (n_seed_paths, n_eval, args.map_max_k_within_split), dtype=np.float32)
    clust_seeds, clust_pred_seeds, probe_seeds, probe_pred_seeds = [], [], [], []
    seed_L_list = []
    n_valid = 0
    for seed_path in seed_paths:
        L = np.load(seed_path)
        if L.shape != (d_out, d_in):
            print(f"  [Warning] Shape mismatch for {seed_path}: expected "
                  f"{(d_out, d_in)}, got {L.shape}. Skipping seed.")
            continue
        L = jnp.asarray(L, dtype=jnp.float32)
        knn_pq_stack[n_valid] = knn_correct_per_query(
            train_emb, train_lab, eval_emb, eval_lab, L, args.knn_max_k, n_classes=args.n_classes)
        if not can_stream:
            prec_pq_stack[n_valid] = retrieval_per_query(
                train_emb, train_lab, eval_emb, eval_lab, L, args.precision_max_k, "precision")
            map_pq_stack[n_valid] = retrieval_per_query(
                train_emb, train_lab, eval_emb, eval_lab, L, args.map_max_k, "map")
        prec_within_split_pq_stack[n_valid] = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L, args.precision_max_k_within_split, "precision")
        map_within_split_pq_stack[n_valid] = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L, args.map_max_k_within_split, "map")
        c_metrics, c_pred = _clustering_metrics(eval_emb, eval_lab, L, n_clusters=args.n_classes)
        clust_seeds.append(c_metrics)
        clust_pred_seeds.append(c_pred)
        p_acc, p_f1, p_pred = _logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L, args.n_classes, max_iter=args.probe_max_iter)
        probe_seeds.append((p_acc, p_f1))
        probe_pred_seeds.append(p_pred)
        seed_L_list.append(L)
        n_valid += 1
        print(f"  [{os.path.basename(seed_path)}] done")

    if n_valid == 0:
        print(f"  [Warning] No valid seeds evaluated for {model}; skipping.")
        return
    if n_valid < n_seed_paths:
        knn_pq_stack = knn_pq_stack[:n_valid]
        if not can_stream:
            prec_pq_stack = prec_pq_stack[:n_valid]
            map_pq_stack = map_pq_stack[:n_valid]
        prec_within_split_pq_stack = prec_within_split_pq_stack[:n_valid]
        map_within_split_pq_stack = map_within_split_pq_stack[:n_valid]

    knn_curve_per_seed = knn_pq_stack.mean(axis=1)              # (S, knn_max_k)
    knn_curve_mean = knn_curve_per_seed.mean(axis=0)
    knn_curve_std = knn_curve_per_seed.std(axis=0)

    prec_within_split_curve_per_seed = prec_within_split_pq_stack.mean(axis=1)
    prec_within_split_curve_mean = prec_within_split_curve_per_seed.mean(axis=0)
    prec_within_split_curve_std = prec_within_split_curve_per_seed.std(axis=0)

    map_within_split_curve_per_seed = map_within_split_pq_stack.mean(axis=1)
    map_within_split_curve_mean = map_within_split_curve_per_seed.mean(axis=0)
    map_within_split_curve_std = map_within_split_curve_per_seed.std(axis=0)

    # same baseline Ls for streamed precision and map; order doesn't matter, results keyed by label
    baseline_Ls = [("full", L_full)]
    if L_pca is not None:
        baseline_Ls.append(("pca", L_pca))
    if L_lmnn is not None:
        baseline_Ls.append(("lmnn", L_lmnn))
    if L_lda is not None:
        baseline_Ls.append(("lda", L_lda))

    prec_baseline_curves = map_baseline_curves = None
    if can_stream:
        prec_seed_curves, prec_baseline_curves = _streamed_curve_sums(
            train_emb, train_lab, eval_emb, eval_lab, seed_L_list, baseline_Ls,
            args.precision_max_k, "precision", args.eval_query_chunk)
        map_seed_curves, map_baseline_curves = _streamed_curve_sums(
            train_emb, train_lab, eval_emb, eval_lab, seed_L_list, baseline_Ls,
            args.map_max_k, "map", args.eval_query_chunk)
        prec_curve_mean = prec_seed_curves.mean(axis=0)
        prec_curve_std = prec_seed_curves.std(axis=0)
        map_curve_mean = map_seed_curves.mean(axis=0)
        map_curve_std = map_seed_curves.std(axis=0)
        prec_full_curve = prec_baseline_curves["full"]
        prec_pca_curve = prec_baseline_curves.get("pca")
        prec_lmnn_curve = prec_baseline_curves.get("lmnn")
        prec_lda_curve = prec_baseline_curves.get("lda")
        map_full_curve = map_baseline_curves["full"]
        map_pca_curve = map_baseline_curves.get("pca")
        map_lmnn_curve = map_baseline_curves.get("lmnn")
        map_lda_curve = map_baseline_curves.get("lda")
    else:
        # baseline prec/map curves already set above with the eager baseline calls
        prec_curve_per_seed = prec_pq_stack.mean(axis=1)
        prec_curve_mean = prec_curve_per_seed.mean(axis=0)
        prec_curve_std = prec_curve_per_seed.std(axis=0)
        map_curve_per_seed = map_pq_stack.mean(axis=1)
        map_curve_mean = map_curve_per_seed.mean(axis=0)
        map_curve_std = map_curve_per_seed.std(axis=0)

    ks_knn = list(range(1, args.knn_max_k + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_knn_curve.csv"), ks_knn,
        full_vals=knn_full_pq.mean(axis=0),
        pca_vals=(knn_pca_pq.mean(axis=0) if knn_pca_pq is not None else None),
        lmnn_vals=(knn_lmnn_pq.mean(axis=0) if knn_lmnn_pq is not None else None),
        lda_vals=(knn_lda_pq.mean(axis=0) if knn_lda_pq is not None else None),
        learned_mean=knn_curve_mean, learned_std=knn_curve_std)

    ks_prec = list(range(1, args.precision_max_k + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_precision_curve.csv"), ks_prec,
        full_vals=prec_full_curve, pca_vals=prec_pca_curve,
        lmnn_vals=prec_lmnn_curve,
        lda_vals=prec_lda_curve,
        learned_mean=prec_curve_mean, learned_std=prec_curve_std)

    ks_prec_within_split = list(range(1, args.precision_max_k_within_split + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_precision_within_split_curve.csv"), ks_prec_within_split,
        full_vals=prec_full_within_split_pq.mean(axis=0),
        pca_vals=(prec_pca_within_split_pq.mean(axis=0) if prec_pca_within_split_pq is not None else None),
        lmnn_vals=(prec_lmnn_within_split_pq.mean(axis=0) if prec_lmnn_within_split_pq is not None else None),
        lda_vals=(prec_lda_within_split_pq.mean(axis=0) if prec_lda_within_split_pq is not None else None),
        learned_mean=prec_within_split_curve_mean, learned_std=prec_within_split_curve_std)

    ks_map = list(range(1, args.map_max_k + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_map_curve.csv"), ks_map,
        full_vals=map_full_curve, pca_vals=map_pca_curve,
        lmnn_vals=map_lmnn_curve,
        lda_vals=map_lda_curve,
        learned_mean=map_curve_mean, learned_std=map_curve_std)

    ks_map_within_split = list(range(1, args.map_max_k_within_split + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_map_within_split_curve.csv"), ks_map_within_split,
        full_vals=map_full_within_split_curve, pca_vals=map_pca_within_split_curve,
        lmnn_vals=map_lmnn_within_split_curve,
        lda_vals=map_lda_within_split_curve,
        learned_mean=map_within_split_curve_mean, learned_std=map_within_split_curve_std)

    print(f"  k-NN best k={ks_knn[int(np.argmax(knn_curve_mean))]}: "
          f"{knn_curve_mean.max():.3%} (learned mean)")
    print(f"  precision@{args.precision_max_k}: {prec_curve_mean[-1]:.3%} (learned mean)")
    print(f"  MAP@{args.map_max_k}: {map_curve_mean[-1]:.3%} (learned mean)")
    print(f"  MAP@{args.map_max_k_within_split} (within-split): {map_within_split_curve_mean[-1]:.3%} (learned mean)")

    for k in args.map_at_k:
        if k <= args.map_max_k:
            idx = k - 1
            summary_rows.append(dict(
                model=model, metric="map", k=k,
                full_rank=map_full_curve[idx],
                pca=(map_pca_curve[idx] if map_pca_curve is not None else ""),
                lmnn=(map_lmnn_curve[idx] if map_lmnn_curve is not None else ""),
                lda=(map_lda_curve[idx] if map_lda_curve is not None else ""),
                learned_mean=map_curve_mean[idx], learned_std=map_curve_std[idx],
            ))
            print(f"  MAP@{k}: {map_curve_mean[idx]:.3%} +/- {map_curve_std[idx]:.3%}")
        else:
            print(f"  [Warning] --map_at_k {k} exceeds --map_max_k={args.map_max_k}; "
                  f"skipping in summary.")

        if k <= args.map_max_k_within_split:
            idx = k - 1
            summary_rows.append(dict(
                model=model, metric="map_within_split", k=k,
                full_rank=map_full_within_split_curve[idx],
                pca=(map_pca_within_split_curve[idx] if map_pca_within_split_curve is not None else ""),
                lmnn=(map_lmnn_within_split_curve[idx] if map_lmnn_within_split_curve is not None else ""),
                lda=(map_lda_within_split_curve[idx] if map_lda_within_split_curve is not None else ""),
                learned_mean=map_within_split_curve_mean[idx], learned_std=map_within_split_curve_std[idx],
            ))
            print(f"  MAP@{k} (within-split): {map_within_split_curve_mean[idx]:.3%} +/- {map_within_split_curve_std[idx]:.3%}")
        else:
            print(f"  [Warning] --map_at_k {k} exceeds --map_max_k_within_split="
                  f"{args.map_max_k_within_split}; skipping within-split row in summary.")

    for metric_name in ("cluster_acc", "nmi", "ari"):
        learned_vals = np.array([c[metric_name] for c in clust_seeds])
        summary_rows.append(dict(
            model=model, metric=metric_name, k=args.n_classes,
            full_rank=clust_full[metric_name],
            pca=(clust_pca[metric_name] if clust_pca is not None else ""),
            lmnn=(clust_lmnn[metric_name] if clust_lmnn is not None else ""),
            lda=(clust_lda[metric_name] if clust_lda is not None else ""),
            learned_mean=learned_vals.mean(), learned_std=learned_vals.std(),
        ))
        print(f"  {metric_name}: {learned_vals.mean():.3%} +/- {learned_vals.std():.3%}")

    probe_acc_vals = np.array([p[0] for p in probe_seeds])
    probe_f1_vals = np.array([p[1] for p in probe_seeds])
    summary_rows.append(dict(
        model=model, metric="probe_acc", k="",
        full_rank=probe_full[0],
        pca=(probe_pca[0] if probe_pca is not None else ""),
        lmnn=(probe_lmnn[0] if probe_lmnn is not None else ""),
        lda=(probe_lda[0] if probe_lda is not None else ""),
        learned_mean=probe_acc_vals.mean(), learned_std=probe_acc_vals.std(),
    ))
    print(f"  probe accuracy: {probe_acc_vals.mean():.3%} +/- {probe_acc_vals.std():.3%}")
    summary_rows.append(dict(
        model=model, metric="probe_macro_f1", k="",
        full_rank=probe_full[1],
        pca=(probe_pca[1] if probe_pca is not None else ""),
        lmnn=(probe_lmnn[1] if probe_lmnn is not None else ""),
        lda=(probe_lda[1] if probe_lda is not None else ""),
        learned_mean=probe_f1_vals.mean(), learned_std=probe_f1_vals.std(),
    ))
    print(f"  probe macro-F1: {probe_f1_vals.mean():.3%} +/- {probe_f1_vals.std():.3%}")

    if args.bootstrap:
        eval_lab_arr = np.asarray(eval_lab)

        # drop full-rank from the baseline dicts unless d_out == d_in (see bootstrap_full)
        _fb = lambda x: x if bootstrap_full else None
        _fb_L = lambda L: L if bootstrap_full else None

        probe_pred_stack = np.stack(probe_pred_seeds, axis=0)  # (S, N) predicted class ids
        probe_correct_stack = (probe_pred_stack == eval_lab_arr).astype(np.float64)
        probe_full_correct = (probe_full[2] == eval_lab_arr).astype(np.float64)
        probe_pca_correct = ((probe_pca[2] == eval_lab_arr).astype(np.float64)
                              if probe_pca is not None else None)
        probe_lmnn_correct = ((probe_lmnn[2] == eval_lab_arr).astype(np.float64)
                               if probe_lmnn is not None else None)
        probe_lda_correct = ((probe_lda[2] == eval_lab_arr).astype(np.float64)
                              if probe_lda is not None else None)

        clust_pred_stack = np.stack(clust_pred_seeds, axis=0)  # (S, N) cluster ids

        # precision/MAP/knn/probe_acc are per-query averages (resample + remean);
        # cluster_acc/nmi/ari/probe_macro_f1 are whole-sample stats recomputed from
        # (pred, y) on every resample -- hence two dicts (see _bootstrap_all_ci).
        #
        # insertion order matters (knn, precision, precision_within_split, map,
        # map_within_split, probe_acc): _bootstrap_curve_weights draws each has-k
        # metric from one shared rng stream, so which metric gets which draw depends
        # on this order, not just --bootstrap_seed. streamed precision/map
        # (kind="streamed" when can_stream) stay in the same dict so draws match the
        # all-materialized path
        if can_stream:
            precision_entry = dict(
                kind="streamed", train_emb=train_emb, train_lab=train_lab,
                eval_emb=eval_emb, eval_lab=eval_lab, seed_Ls=seed_L_list,
                max_k=args.precision_max_k, metric="precision",
                full=_fb_L(L_full), pca=L_pca, lmnn=L_lmnn, lda=L_lda,
                learned_curve=prec_curve_mean, baseline_curves=prec_baseline_curves,
                has_k=True,
            )
            map_entry = dict(
                kind="streamed", train_emb=train_emb, train_lab=train_lab,
                eval_emb=eval_emb, eval_lab=eval_lab, seed_Ls=seed_L_list,
                max_k=args.map_max_k, metric="map",
                full=_fb_L(L_full), pca=L_pca, lmnn=L_lmnn, lda=L_lda,
                learned_curve=map_curve_mean, baseline_curves=map_baseline_curves,
                has_k=True,
            )
        else:
            precision_entry = dict(pq_stack=prec_pq_stack, full=_fb(prec_full_pq),
                                    pca=prec_pca_pq, lmnn=prec_lmnn_pq, lda=prec_lda_pq, has_k=True)
            map_entry = dict(pq_stack=map_pq_stack, full=_fb(map_full_pq),
                              pca=map_pca_pq, lmnn=map_lmnn_pq, lda=map_lda_pq, has_k=True)
        linear_metrics = dict(
            knn=dict(pq_stack=knn_pq_stack, full=_fb(knn_full_pq), pca=knn_pca_pq,
                      lmnn=knn_lmnn_pq, lda=knn_lda_pq, has_k=True),
            precision=precision_entry,
            precision_within_split=dict(pq_stack=prec_within_split_pq_stack, full=_fb(prec_full_within_split_pq),
                                         pca=prec_pca_within_split_pq, lmnn=prec_lmnn_within_split_pq, lda=prec_lda_within_split_pq, has_k=True),
            map=map_entry,
            map_within_split=dict(pq_stack=map_within_split_pq_stack, full=_fb(map_full_within_split_pq),
                                   pca=map_pca_within_split_pq, lmnn=map_lmnn_within_split_pq, lda=map_lda_within_split_pq, has_k=True),
            probe_acc=dict(pq_stack=probe_correct_stack, full=_fb(probe_full_correct),
                            pca=probe_pca_correct, lmnn=probe_lmnn_correct, lda=probe_lda_correct, has_k=False),
        )

        n_clusters = args.n_classes

        # cluster_acc needs a cluster<->class permutation per pred array. exact when K!
        # is small enough to enumerate (max trace over all permutations IS the Hungarian
        # objective, just vectorized). above that (dbpedia, 14! perms) the full-data
        # optimal match is frozen instead of re-solving Hungarian per replicate -- see
        # _cluster_acc_from_contingency
        if math.factorial(n_clusters) <= 40320:  # <= 8!; keeps the (B, K!) intermediate small
            _cluster_acc_perms = np.array(list(itertools.permutations(range(n_clusters))))

            def _cluster_acc_stat_for_pred(pred):
                return lambda conf: _cluster_acc_from_contingency(conf, _cluster_acc_perms)
        else:
            def _cluster_acc_stat_for_pred(pred):
                _, perm = _cluster_acc_stat(pred, eval_lab_arr, n_clusters, return_perm=True)
                return lambda conf: _cluster_acc_from_contingency(conf, perm[None, :])

        # all closed-form in a contingency table -> vectorized bootstrap (_contingency_bootstrap_reps)
        contingency_metrics = dict(
            cluster_acc=dict(seed_preds=clust_pred_stack, full=_fb(clust_full_pred),
                              pca=clust_pca_pred, lmnn=clust_lmnn_pred, lda=clust_lda_pred,
                              point_stat_fn=lambda pred, y: _cluster_acc_stat(pred, y, n_clusters),
                              stat_for_pred=_cluster_acc_stat_for_pred),
            nmi=dict(seed_preds=clust_pred_stack, full=_fb(clust_full_pred),
                     pca=clust_pca_pred, lmnn=clust_lmnn_pred, lda=clust_lda_pred,
                     point_stat_fn=lambda pred, y: normalized_mutual_info_score(y, pred),
                     stat_for_pred=lambda pred: _nmi_from_contingency),
            ari=dict(seed_preds=clust_pred_stack, full=_fb(clust_full_pred),
                     pca=clust_pca_pred, lmnn=clust_lmnn_pred, lda=clust_lda_pred,
                     point_stat_fn=lambda pred, y: adjusted_rand_score(y, pred),
                     stat_for_pred=lambda pred: _ari_from_contingency),
            probe_macro_f1=dict(seed_preds=probe_pred_stack,
                                 full=_fb(probe_full[2]),
                                 pca=(probe_pca[2] if probe_pca is not None else None),
                                 lmnn=(probe_lmnn[2] if probe_lmnn is not None else None),
                                 lda=(probe_lda[2] if probe_lda is not None else None),
                                 point_stat_fn=lambda pred, y: f1_score(y, pred, average="macro", zero_division=0),
                                 stat_for_pred=lambda pred: _macro_f1_from_contingency),
        )

        _bootstrap_all_ci(model, args, eval_lab_arr, linear_metrics, contingency_metrics,
                          backend_info)
        _bootstrap_knn_best_k(
            model, args, eval_lab_arr, knn_pq_stack, knn_curve_mean,
            baselines=[("full", knn_full_pq, bootstrap_full),
                       ("pca", knn_pca_pq, True),
                       ("lmnn", knn_lmnn_pq, True),
                       ("lda", knn_lda_pq, True)])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    _all_models = list(MODEL_REGISTRY.keys())
    parser.add_argument("--models", nargs="+", default=_all_models,
        choices=_all_models, metavar="MODEL",
        help=f"Which model(s) to evaluate. Any subset of: {_all_models}.")
    parser.add_argument("--metrics_dir", required=True,
        help="Directory containing {model}_seed*.npy learned L matrices.")
    parser.add_argument("--dataset", default="ag_news",
        help="Dataset subdir under embeddings/ (e.g. ag_news).")
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--split", default="test", choices=["train", "test"],
        help="Which split to evaluate on (default: test).")
    parser.add_argument("--probe_max_iter", type=int, default=100000,
        help="Maximum number of L-BFGS iterations for the logistic regression probe.")
    parser.add_argument("--knn_max_k", type=int, default=1000,
        help="Evaluate k-NN accuracy for every integer k in [1, knn_max_k].")
    # None -> resolved per model in _process_model: min train class size for
    # eval->training, min eval class size minus one for within-split
    parser.add_argument("--precision_max_k", type=int, default=None,
        help="Evaluate eval->training precision@k for every integer k in [1, precision_max_k]. "
             "Default: smallest per-class count in train.")
    parser.add_argument("--precision_max_k_within_split", type=int, default=None,
        help="Evaluate within-split (eval->eval, self-excluded) precision@k for every "
             "integer k in [1, precision_max_k_within_split]. Default: smallest per-class "
             "count in eval minus 1 (self-excluded).")
    parser.add_argument("--map_max_k", type=int, default=None,
        help="Evaluate eval->training MAP@k for every integer k in [1, map_max_k] (the "
             "dense curve). Default: smallest per-class count in train. Beyond R_q "
             "= per-class size the metric's denominator freezes and it transitions into "
             "whole-corpus AP instead.")
    parser.add_argument("--map_max_k_within_split", type=int, default=None,
        help="Evaluate within-split (eval->eval, self-excluded) MAP@k for every "
             "integer k in [1, map_max_k_within_split]. Default: smallest per-class "
             "count in eval minus 1 (self-excluded).")
    parser.add_argument("--map_at_k", type=int, nargs="+",
        default=[1, 5, 10, 50, 100, 1000, 1899],
        help="Checkpoint k value(s) (must each be <= map_max_k) also reported as "
             "individual rows in summary_metrics.csv.")
    parser.add_argument("--out_dir", required=True,
        help="Directory to write output CSVs.")
    parser.add_argument("--summary_csv", type=str, default=None,
        help="Path to write summary_metrics.csv. Defaults to <out_dir>/summary_metrics.csv.")
    parser.add_argument("--eval_LDA", action="store_true",
        help="Also evaluate the Fisher LDA baseline (baselines/lda/ cache, rank n_classes-1). "
             "Compared regardless of the learned rank, like eval_learned_metric_lda.py.")
    parser.add_argument("--eval_LMNN", action="store_true",
        help="Also evaluate the cached LMNN baseline (see "
             "src/lmnn_gpu_precompute.py). Requires --lmnn_rank.")
    parser.add_argument("--lmnn_rank", type=int, default=None,
        help="Rank of the cached LMNN baseline to load (must match the "
             "--rank used with src/lmnn_gpu_precompute.py).")
    parser.add_argument("--bootstrap", action="store_true",
        help="Also compute two-level paired bootstrap confidence intervals for every "
             "evaluation metric (see _bootstrap_all_ci): knn/precision/precision_"
             "within_split/map/map_within_split at every evaluated k by default "
             "(or only k values explicitly selected with --bootstrap_k), plus "
             "cluster_acc/nmi/ari/probe_acc/probe_macro_f1 (no k). Reuses the dense "
             "per-query arrays already computed for the curves above. Writes "
             "{model}_bootstrap_ci.csv per model.")
    parser.add_argument("--n_bootstrap", type=int, default=5000,
        help="Number of bootstrap replicates. Only used with --bootstrap.")
    parser.add_argument("--bootstrap_seed", type=int, default=2026,
        help="RNG seed for the bootstrap resampling. This is independent of, "
             "and must never be confused with, the training seeds 0-4 used "
             "to produce the {model}_seed*.npy files. Only used with --bootstrap.")
    parser.add_argument("--nmi_bootstrap", choices=["own", "shared"], default="own",
        help="Draw NMI replicates from a fresh generator seeded with --bootstrap_seed "
             "('own') or from the shared stream after cluster accuracy ('shared').")
    parser.add_argument("--ci", type=float, default=0.95,
        help="Confidence level (e.g. 0.95 for a 95%% CI). Only used with --bootstrap.")
    parser.add_argument("--bootstrap_k", type=int, nargs="+", default=None,
        help="Optional k value(s) to bootstrap CIs for, applied to every k-indexed metric. "
             "When omitted, CIs are computed for every evaluated k for each metric. "
             "(knn, precision, precision_within_split, map, map_within_split). A "
             "k exceeding a given metric's own max_k is skipped for that metric only "
             "(with a warning), not an error -- e.g. k=100 bootstraps fine for "
             "precision (max_k up to --precision_max_k) but is silently skipped for "
             "knn if --knn_max_k < 100. cluster_acc/nmi/ari/probe_acc/probe_macro_f1 "
             "aren't k-indexed and always get one CI regardless of this flag. Only "
             "used with --bootstrap.")
    parser.add_argument("--bootstrap_backend", choices=["auto", "gpu", "cpu"], default="auto",
        help="Where to run the dense-curve (knn/precision*/map*) bootstrap matmuls "
             "(_bootstrap_curve_block / _bootstrap_curve_block_gpu). 'auto' (default) "
             "uses a JAX GPU device if one is visible and falls back to CPU with a "
             "warning otherwise; 'gpu' requires one and errors out immediately if "
             "none is visible. 'cpu' always uses NumPy. "
             "Only used with --bootstrap. Non-dense-curve metrics (cluster_acc/nmi/"
             "ari/probe_acc/probe_macro_f1) are unaffected either way.")
    parser.add_argument("--bootstrap_block_k", type=int, default=512,
        help="Number of curve k-values processed per bootstrap block (bounds peak "
             "memory for long dense curves; see --bootstrap_backend). Does not change "
             "results -- only how the k-axis is partitioned. Only used with --bootstrap.")
    parser.add_argument("--bootstrap_block_b", type=int, default=0,
        help="Number of bootstrap replicates processed per GPU block. 0 (default) "
             "picks a conservative value automatically from --n_bootstrap and the "
             "eval pool size (see _auto_block_b). Does not change results -- only "
             "how the replicate axis is partitioned. Only used with "
             "--bootstrap_backend gpu/auto-resolved-to-gpu.")
    parser.add_argument("--eval_query_chunk", type=int, default=4096,
        help="Query-chunk size for the streamed precision/map (eval->training) curves "
             "and bootstrap (see _streamed_curve_sums/_streamed_bootstrap_reps) -- "
             "bounds peak host memory to O(chunk * max_k) instead of O(n_eval * "
             "max_k) for those two metrics. Does not change results, only how the "
             "query axis is partitioned. Only used when train_emb/eval_emb are "
             "distinct arrays (i.e. --split test, not --split train).")

    args = parser.parse_args()
    if args.bootstrap_k is not None and any(k < 1 for k in args.bootstrap_k):
        parser.error("--bootstrap_k values must be positive integers")
    if args.eval_LMNN and args.lmnn_rank is None:
        parser.error("--eval_LMNN requires --lmnn_rank")
    if args.bootstrap_block_k < 1:
        parser.error("--bootstrap_block_k must be a positive integer")
    if args.bootstrap_block_b < 0:
        parser.error("--bootstrap_block_b must be >= 0 (0 = auto)")
    if args.eval_query_chunk < 1:
        parser.error("--eval_query_chunk must be a positive integer")
    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = args.summary_csv or os.path.join(args.out_dir, "summary_metrics.csv")
    summary_dir = os.path.dirname(summary_path)
    if summary_dir:
        os.makedirs(summary_dir, exist_ok=True)

    # resolved once; every model/metric shares one backend
    backend_info = _resolve_bootstrap_backend(args) if args.bootstrap else None

    summary_rows = []
    for model in args.models:
        _process_model(model, args, summary_rows, backend_info)
        # rewrite after every model so a crash keeps partial results
        if summary_rows:
            with open(summary_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)

    elapsed = time.time() - t_start
    print(f"\n  Time: {format_duration(elapsed)}  |  Peak RSS: {get_max_memory_mb():.1f} MB")


if __name__ == "__main__":
    main()
