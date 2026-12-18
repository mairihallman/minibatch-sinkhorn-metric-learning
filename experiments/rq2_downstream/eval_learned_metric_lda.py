#!/usr/bin/env python
"""Downstream evaluation of saved L matrices against Fisher LDA.

Variant of src/eval_learned_metric.py with Fisher LDA as the only baseline. Loads
lda_{dataset}_{model}_rank{n_classes - 1}.npy from --lda_dir (default: baselines/lda,
from src/lda_precompute.py) and compares against it regardless of the learned output
dimension. Adds --nmi_average to set the NMI averaging method (default: arithmetic) and
omits the peak-kNN bootstrap (use knn_best_lda.py for peak kNN).

For precision and MAP, max k defaults to the size of the smallest training class
(against the training set) and the size of the smallest evaluation class minus one
(within-split). On the test split, this gives 30,000/1,899 for AG News and 40,000/4,999
for DBpedia. With --bootstrap, uses the paired two-level bootstrap of
eval_learned_metric.py. NMI is drawn as with eval_learned_metric.py --nmi_bootstrap
shared.

Outputs under --out_dir:
  - {model}_{knn,precision,precision_within_split,map,map_within_split}_curve.csv:
    k,lda,learned_mean,learned_std
  - {model}_bootstrap_ci.csv (--bootstrap only): quantity in {learned, delta_lda}.
    delta_lda = learned - LDA
  - summary_metrics.csv (one file for all models; --summary_csv changes the path):
    model,metric,k,lda,learned_mean,learned_std

Example:
  python experiments/rq2_downstream/eval_learned_metric_lda.py \\
    --dataset ag_news --n_classes 4 --models word2vec glove fasttext mpnet bge \\
    --metrics_dir outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics \\
    --out_dir outputs/rq2_downstream/ag_news/d_out64/lda --bootstrap
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import copy
import csv
import functools
import itertools
import math
import sys
import time

import numpy as np
import threadpoolctl
import jax
import jax.numpy as jnp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metric_learning import (
    load_subset_pooled,
    knn_correct_per_query,
    retrieval_per_query,
    format_duration,
    get_max_memory_mb,
)
from eval_learned_metric import (
    MODEL_REGISTRY,
    _min_class_count,
    _find_seed_paths,
    _streamed_curve_sums,
    _stratified_indices,
    _bootstrap_replicates,
    _bootstrap_curve_weights,
    _bootstrap_curve_block,
    _bootstrap_curve_block_gpu,
    _auto_block_b,
    _streamed_bootstrap_reps,
    _percentile_ci,
    _percentile_ci_block,
    _colwise_std,
    _resolve_bootstrap_backend,
    _contingency_bootstrap_reps,
    _ari_from_contingency,
    _macro_f1_from_contingency,
    _cluster_acc_from_contingency,
    _cluster_acc_stat,
    _logreg_probe,
    _nmi_from_contingency,
)

_SIMUL_SE_FLOOR = 1e-12  # a delta column w/ ~zero spread would otherwise own the standardized max


def _write_curve_csv(path, ks, lda_vals, learned_mean, learned_std):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "lda", "learned_mean", "learned_std"])
        for i, k in enumerate(ks):
            lda_v = "" if lda_vals is None else lda_vals[i]
            writer.writerow([k, lda_v, learned_mean[i], learned_std[i]])


def _clustering_metrics_nmi(emb, labels, L, n_clusters, nmi_average, seed=0):
    """Same as eval_learned_metric._clustering_metrics, but passes nmi_average."""
    with threadpoolctl.threadpool_limits(limits=1):
        Z = np.asarray(emb) @ np.asarray(L).T
        y = np.asarray(labels)
        pred = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(Z)
    metrics = dict(
        cluster_acc=float(_cluster_acc_stat(pred, y, n_clusters)),
        nmi=float(normalized_mutual_info_score(y, pred, average_method=nmi_average)),
        ari=float(adjusted_rand_score(y, pred)),
    )
    return metrics, pred


def _bootstrap_all_ci(model, args, eval_lab, linear_metrics, contingency_metrics,
                       backend_info):
    """Same as _bootstrap_all_ci in src/eval_learned_metric.py, except it compares only
    against LDA and always draws NMI from the shared generator.
    """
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
        return [("lda", d["lda"])] if d.get("lda") is not None else []

    for metric_name, d in linear_metrics.items():
        has_k = d["has_k"]
        kind = d.get("kind", "materialized")
        baselines = _baselines(d)

        if has_k and kind == "streamed":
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

            t0 = time.time()
            seed_weights, query_weights = _bootstrap_curve_weights(
                n_seeds, class_indices, args.n_bootstrap, rng)
            dt_weights = time.time() - t0

            simul_accum = {lab: np.zeros(args.n_bootstrap) for lab, _ in baselines}
            simul_se = {lab: [] for lab, _ in baselines}
            simul_point = {lab: [] for lab, _ in baselines}
            simul_rows = {lab: [] for lab, _ in baselines}

            backend = backend_info["backend"]
            block_k = backend_info["block_k"]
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

                learned_los, learned_his = _percentile_ci_block(learned_reps_block, args.ci)
                baseline_stats = {}
                for lab, arr in baselines:
                    baseline_points = arr[:, k_indices].mean(axis=0)
                    delta_block = learned_reps_block - baseline_reps[lab]
                    delta_points = learned_points - baseline_points
                    delta_los, delta_his = _percentile_ci_block(delta_block, args.ci)
                    ses = _colwise_std(delta_block)
                    safe_ses = np.where(ses >= _SIMUL_SE_FLOOR, ses, np.inf)
                    ratios = np.abs(delta_block - delta_points[None, :]) / safe_ses[None, :]
                    np.maximum(simul_accum[lab], ratios.max(axis=1), out=simul_accum[lab])
                    simul_se[lab].extend(ses.tolist())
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
        learned_reps, baseline_reps = _contingency_bootstrap_reps(
            args, class_indices, seed_preds, baselines, stat_for_pred, rng)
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

    args = copy.copy(args)
    train_cls_min = _min_class_count(train_lab, args.n_classes)
    eval_cls_min = _min_class_count(eval_lab, args.n_classes) - 1
    if args.precision_max_k is None:
        args.precision_max_k = train_cls_min
    if args.map_max_k is None:
        args.map_max_k = train_cls_min
    if args.precision_max_k_within_split is None:
        args.precision_max_k_within_split = eval_cls_min
    if args.map_max_k_within_split is None:
        args.map_max_k_within_split = eval_cls_min

    L0 = np.load(seed_paths[0])
    d_out, d_in = L0.shape
    print(f"  L shape: {L0.shape}  (d_out={d_out}, d_in={d_in})")

    lda_rank = args.n_classes - 1
    lda_path = os.path.join(args.lda_dir, f"lda_{args.dataset}_{model}_rank{lda_rank}.npy")
    L_lda = jnp.asarray(np.load(lda_path), dtype=jnp.float32)
    # lda keeps its own rank even when it differs from d_out
    print(f"  learned L shape: {(d_out, d_in)}  |  LDA L shape: {tuple(L_lda.shape)}")

    can_stream = eval_emb is not train_emb

    knn_lda_pq = knn_correct_per_query(
        train_emb, train_lab, eval_emb, eval_lab, L_lda, args.knn_max_k, n_classes=args.n_classes)
    prec_lda_pq = map_lda_pq = prec_lda_curve = map_lda_curve = None
    if not can_stream:
        prec_lda_pq = retrieval_per_query(
            train_emb, train_lab, eval_emb, eval_lab, L_lda, args.precision_max_k, "precision")
        prec_lda_curve = prec_lda_pq.mean(axis=0)
        map_lda_pq = retrieval_per_query(
            train_emb, train_lab, eval_emb, eval_lab, L_lda, args.map_max_k, "map")
        map_lda_curve = map_lda_pq.mean(axis=0)
    prec_lda_within_split_pq = retrieval_per_query(
        eval_emb, eval_lab, eval_emb, eval_lab, L_lda, args.precision_max_k_within_split, "precision")
    map_lda_within_split_pq = retrieval_per_query(
        eval_emb, eval_lab, eval_emb, eval_lab, L_lda, args.map_max_k_within_split, "map")
    map_lda_within_split_curve = map_lda_within_split_pq.mean(axis=0)
    clust_lda, clust_lda_pred = _clustering_metrics_nmi(
        eval_emb, eval_lab, L_lda, n_clusters=args.n_classes, nmi_average=args.nmi_average)
    probe_lda = _logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L_lda, args.n_classes, max_iter=args.probe_max_iter)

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
        c_metrics, c_pred = _clustering_metrics_nmi(
            eval_emb, eval_lab, L, n_clusters=args.n_classes, nmi_average=args.nmi_average)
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

    knn_curve_per_seed = knn_pq_stack.mean(axis=1)
    knn_curve_mean = knn_curve_per_seed.mean(axis=0)
    knn_curve_std = knn_curve_per_seed.std(axis=0)

    prec_within_split_curve_per_seed = prec_within_split_pq_stack.mean(axis=1)
    prec_within_split_curve_mean = prec_within_split_curve_per_seed.mean(axis=0)
    prec_within_split_curve_std = prec_within_split_curve_per_seed.std(axis=0)

    map_within_split_curve_per_seed = map_within_split_pq_stack.mean(axis=1)
    map_within_split_curve_mean = map_within_split_curve_per_seed.mean(axis=0)
    map_within_split_curve_std = map_within_split_curve_per_seed.std(axis=0)

    baseline_Ls = [("lda", L_lda)]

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
        prec_lda_curve = prec_baseline_curves["lda"]
        map_lda_curve = map_baseline_curves["lda"]
    else:
        prec_curve_per_seed = prec_pq_stack.mean(axis=1)
        prec_curve_mean = prec_curve_per_seed.mean(axis=0)
        prec_curve_std = prec_curve_per_seed.std(axis=0)
        map_curve_per_seed = map_pq_stack.mean(axis=1)
        map_curve_mean = map_curve_per_seed.mean(axis=0)
        map_curve_std = map_curve_per_seed.std(axis=0)

    ks_knn = list(range(1, args.knn_max_k + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_knn_curve.csv"), ks_knn,
        lda_vals=knn_lda_pq.mean(axis=0),
        learned_mean=knn_curve_mean, learned_std=knn_curve_std)

    ks_prec = list(range(1, args.precision_max_k + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_precision_curve.csv"), ks_prec,
        lda_vals=prec_lda_curve,
        learned_mean=prec_curve_mean, learned_std=prec_curve_std)

    ks_prec_within_split = list(range(1, args.precision_max_k_within_split + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_precision_within_split_curve.csv"), ks_prec_within_split,
        lda_vals=prec_lda_within_split_pq.mean(axis=0),
        learned_mean=prec_within_split_curve_mean, learned_std=prec_within_split_curve_std)

    ks_map = list(range(1, args.map_max_k + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_map_curve.csv"), ks_map,
        lda_vals=map_lda_curve,
        learned_mean=map_curve_mean, learned_std=map_curve_std)

    ks_map_within_split = list(range(1, args.map_max_k_within_split + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_map_within_split_curve.csv"), ks_map_within_split,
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
                lda=map_lda_curve[idx],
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
                lda=map_lda_within_split_curve[idx],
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
            lda=clust_lda[metric_name],
            learned_mean=learned_vals.mean(), learned_std=learned_vals.std(),
        ))
        print(f"  {metric_name}: {learned_vals.mean():.3%} +/- {learned_vals.std():.3%}")

    probe_acc_vals = np.array([p[0] for p in probe_seeds])
    probe_f1_vals = np.array([p[1] for p in probe_seeds])
    summary_rows.append(dict(
        model=model, metric="probe_acc", k="",
        lda=probe_lda[0],
        learned_mean=probe_acc_vals.mean(), learned_std=probe_acc_vals.std(),
    ))
    print(f"  probe accuracy: {probe_acc_vals.mean():.3%} +/- {probe_acc_vals.std():.3%}")
    summary_rows.append(dict(
        model=model, metric="probe_macro_f1", k="",
        lda=probe_lda[1],
        learned_mean=probe_f1_vals.mean(), learned_std=probe_f1_vals.std(),
    ))
    print(f"  probe macro-F1: {probe_f1_vals.mean():.3%} +/- {probe_f1_vals.std():.3%}")

    if args.bootstrap:
        eval_lab_arr = np.asarray(eval_lab)

        probe_pred_stack = np.stack(probe_pred_seeds, axis=0)
        probe_correct_stack = (probe_pred_stack == eval_lab_arr).astype(np.float64)
        probe_lda_correct = (probe_lda[2] == eval_lab_arr).astype(np.float64)

        clust_pred_stack = np.stack(clust_pred_seeds, axis=0)

        if can_stream:
            precision_entry = dict(
                kind="streamed", train_emb=train_emb, train_lab=train_lab,
                eval_emb=eval_emb, eval_lab=eval_lab, seed_Ls=seed_L_list,
                max_k=args.precision_max_k, metric="precision",
                lda=L_lda,
                learned_curve=prec_curve_mean, baseline_curves=prec_baseline_curves,
                has_k=True,
            )
            map_entry = dict(
                kind="streamed", train_emb=train_emb, train_lab=train_lab,
                eval_emb=eval_emb, eval_lab=eval_lab, seed_Ls=seed_L_list,
                max_k=args.map_max_k, metric="map",
                lda=L_lda,
                learned_curve=map_curve_mean, baseline_curves=map_baseline_curves,
                has_k=True,
            )
        else:
            precision_entry = dict(pq_stack=prec_pq_stack, lda=prec_lda_pq, has_k=True)
            map_entry = dict(pq_stack=map_pq_stack, lda=map_lda_pq, has_k=True)
        linear_metrics = dict(
            knn=dict(pq_stack=knn_pq_stack, lda=knn_lda_pq, has_k=True),
            precision=precision_entry,
            precision_within_split=dict(pq_stack=prec_within_split_pq_stack, lda=prec_lda_within_split_pq, has_k=True),
            map=map_entry,
            map_within_split=dict(pq_stack=map_within_split_pq_stack, lda=map_lda_within_split_pq, has_k=True),
            probe_acc=dict(pq_stack=probe_correct_stack, lda=probe_lda_correct, has_k=False),
        )

        n_clusters = args.n_classes

        if math.factorial(n_clusters) <= 40320:  # <= 8!; keeps the (B, K!) intermediate small
            _cluster_acc_perms = np.array(list(itertools.permutations(range(n_clusters))))

            def _cluster_acc_stat_for_pred(pred):
                return lambda conf: _cluster_acc_from_contingency(conf, _cluster_acc_perms)
        else:
            def _cluster_acc_stat_for_pred(pred):
                _, perm = _cluster_acc_stat(pred, eval_lab_arr, n_clusters, return_perm=True)
                return lambda conf: _cluster_acc_from_contingency(conf, perm[None, :])

        nmi_fn = functools.partial(_nmi_from_contingency, average_method=args.nmi_average)
        nmi_point_fn = functools.partial(normalized_mutual_info_score, average_method=args.nmi_average)

        contingency_metrics = dict(
            cluster_acc=dict(seed_preds=clust_pred_stack, lda=clust_lda_pred,
                              point_stat_fn=lambda pred, y: _cluster_acc_stat(pred, y, n_clusters),
                              stat_for_pred=_cluster_acc_stat_for_pred),
            nmi=dict(seed_preds=clust_pred_stack, lda=clust_lda_pred,
                     point_stat_fn=lambda pred, y: nmi_point_fn(y, pred),
                     stat_for_pred=lambda pred: nmi_fn),
            ari=dict(seed_preds=clust_pred_stack, lda=clust_lda_pred,
                     point_stat_fn=lambda pred, y: adjusted_rand_score(y, pred),
                     stat_for_pred=lambda pred: _ari_from_contingency),
            probe_macro_f1=dict(seed_preds=probe_pred_stack,
                                 lda=probe_lda[2],
                                 point_stat_fn=lambda pred, y: f1_score(y, pred, average="macro", zero_division=0),
                                 stat_for_pred=lambda pred: _macro_f1_from_contingency),
        )

        _bootstrap_all_ci(model, args, eval_lab_arr, linear_metrics, contingency_metrics,
                          backend_info)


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
    parser.add_argument("--lda_dir", default="baselines/lda",
        help="Directory containing lda_{dataset}_{model}_rank{n_classes-1}.npy "
             "(see src/lda_precompute.py).")
    parser.add_argument("--nmi_average", default="arithmetic",
        choices=["arithmetic", "geometric", "min", "max"],
        help="NMI normalizer (sklearn's average_method).")
    parser.add_argument("--probe_max_iter", type=int, default=100000,
        help="Maximum number of L-BFGS iterations for the logistic regression probe.")
    parser.add_argument("--knn_max_k", type=int, default=1000,
        help="Evaluate k-NN accuracy for every integer k in [1, knn_max_k].")
    parser.add_argument("--precision_max_k", type=int, default=None,
        help="Evaluate eval->training precision@k for every integer k in [1, precision_max_k].")
    parser.add_argument("--precision_max_k_within_split", type=int, default=None,
        help="Evaluate within-split (eval->eval, self-excluded) precision@k for every "
             "integer k in [1, precision_max_k_within_split]. Must be <= len(eval) - 1.")
    parser.add_argument("--map_max_k", type=int, default=None,
        help="Evaluate eval->training MAP@k for every integer k in [1, map_max_k].")
    parser.add_argument("--map_max_k_within_split", type=int, default=None,
        help="Evaluate within-split (eval->eval, self-excluded) MAP@k for every "
             "integer k in [1, map_max_k_within_split]. Must be <= len(eval) - 1.")
    parser.add_argument("--map_at_k", type=int, nargs="+",
        default=[1, 5, 10, 50, 100, 1000, 1899],
        help="Checkpoint k value(s) (must each be <= map_max_k) also reported as "
             "individual rows in summary_metrics.csv.")
    parser.add_argument("--out_dir", required=True,
        help="Directory to write output CSVs.")
    parser.add_argument("--summary_csv", type=str, default=None,
        help="Path to write summary_metrics.csv. Defaults to <out_dir>/summary_metrics.csv.")
    parser.add_argument("--bootstrap", action="store_true",
        help="Also compute two-level paired bootstrap confidence intervals for every "
             "evaluation metric vs. the LDA baseline. Writes {model}_bootstrap_ci.csv per model.")
    parser.add_argument("--n_bootstrap", type=int, default=5000,
        help="Number of bootstrap replicates. Only used with --bootstrap.")
    parser.add_argument("--bootstrap_seed", type=int, default=2026,
        help="RNG seed for the bootstrap resampling. Independent of the training seeds "
             "0-4 used to produce the {model}_seed*.npy files. Only used with --bootstrap.")
    parser.add_argument("--ci", type=float, default=0.95,
        help="Confidence level (e.g. 0.95 for a 95%% CI). Only used with --bootstrap.")
    parser.add_argument("--bootstrap_k", type=int, nargs="+", default=None,
        help="Optional k value(s) to bootstrap CIs for, applied to every k-indexed metric. "
             "When omitted, CIs are computed for every evaluated k. Only used with --bootstrap.")
    parser.add_argument("--bootstrap_backend", choices=["auto", "gpu", "cpu"], default="auto",
        help="Where to run the dense-curve bootstrap matmuls. 'auto' (default) uses a JAX "
             "GPU device if visible and falls back to CPU with a warning; 'gpu' requires one "
             "and errors out immediately if none is visible; 'cpu' always uses NumPy. Only "
             "used with --bootstrap.")
    parser.add_argument("--bootstrap_block_k", type=int, default=512,
        help="Number of curve k-values processed per bootstrap block. Only used with --bootstrap.")
    parser.add_argument("--bootstrap_block_b", type=int, default=0,
        help="Number of bootstrap replicates processed per GPU block. 0 (default) picks a "
             "conservative value automatically. Only used with --bootstrap_backend gpu/auto.")
    parser.add_argument("--eval_query_chunk", type=int, default=4096,
        help="Query-chunk size for the streamed precision/map (eval->training) curves and "
             "bootstrap. Only used when train_emb/eval_emb are distinct arrays (--split test).")

    args = parser.parse_args()
    if args.bootstrap_k is not None and any(k < 1 for k in args.bootstrap_k):
        parser.error("--bootstrap_k values must be positive integers")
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

    backend_info = _resolve_bootstrap_backend(args) if args.bootstrap else None

    summary_rows = []
    for model in args.models:
        _process_model(model, args, summary_rows, backend_info)
        if summary_rows:
            with open(summary_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)

    elapsed = time.time() - t_start
    print(f"\n  Time: {format_duration(elapsed)}  |  Peak RSS: {get_max_memory_mb():.1f} MB")


if __name__ == "__main__":
    main()
