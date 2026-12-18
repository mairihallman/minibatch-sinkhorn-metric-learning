#!/usr/bin/env python
"""Within-split precision, MAP and clustering evaluation of saved L matrices.

Variant of src/eval_learned_metric.py that keeps only within-split precision@k and MAP@k
(self-excluded) and k-means clustering. Drops kNN accuracy, precision and MAP against
the training set, the logistic regression probe and the LDA baseline. Adds --nmi_average
to set the NMI averaging method (default: arithmetic).

For precision and MAP, max k defaults to the size of the smallest evaluation class minus
one. On the test split, this gives 1,899 for AG News and 4,999 for DBpedia. With
--bootstrap, uses the paired two-level bootstrap of eval_learned_metric.py. Draws follow
the order precision, MAP, cluster accuracy, NMI, ARI. NMI is drawn as with
eval_learned_metric.py --nmi_bootstrap shared.

Outputs under --out_dir:
  - {model}_{precision,map}_within_split_curve.csv:
    k,full_rank,pca,lmnn,lda,learned_mean,learned_std. lda is always blank; pca is blank
    unless d_out < d_in; lmnn is blank without --eval_LMNN
  - {model}_bootstrap_ci.csv (--bootstrap only): quantity in {learned, delta_full,
    delta_pca, delta_lmnn} (learned minus baseline). delta_full is included only when
    d_out == d_in, delta_pca only when d_out < d_in and delta_lmnn only with --eval_LMNN
  - summary_metrics.csv (one file for all models; --summary_csv changes the path):
    model,metric,k,full_rank,pca,lmnn,learned_mean,learned_std. pca is blank unless
    d_out < d_in; lmnn is blank without --eval_LMNN

Example:
  python experiments/rq2_downstream/eval_learned_metric_within_split.py \\
    --dataset ag_news --n_classes 4 --models word2vec glove fasttext mpnet bge \\
    --metrics_dir outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics \\
    --out_dir outputs/rq2_downstream/ag_news/d_out64/within_split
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
import jax.numpy as jnp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metric_learning import (
    load_subset_pooled,
    retrieval_per_query,
    pca_projection,
    format_duration,
    get_max_memory_mb,
)
from eval_learned_metric import (
    MODEL_REGISTRY,
    _min_class_count,
    _find_seed_paths,
    _write_curve_csv,
    _resolve_bootstrap_backend,
    _bootstrap_all_ci,
    _cluster_acc_stat,
    _ari_from_contingency,
    _cluster_acc_from_contingency,
    _nmi_from_contingency,
)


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
    eval_cls_min = _min_class_count(eval_lab, args.n_classes) - 1
    if args.precision_max_k_within_split is None:
        args.precision_max_k_within_split = eval_cls_min
    if args.map_max_k_within_split is None:
        args.map_max_k_within_split = eval_cls_min

    L0 = np.load(seed_paths[0])
    d_out, d_in = L0.shape
    print(f"  L shape: {L0.shape}  (d_out={d_out}, d_in={d_in})")

    # delta_full drops out of the bootstrap (point estimate stays) when d_out < d_in;
    # why is in eval_learned_metric._process_model
    bootstrap_full = (d_out == d_in)
    L_full = jnp.eye(d_in, dtype=jnp.float32)
    L_pca = pca_projection(train_emb, d_out) if d_out < d_in else None
    if L_pca is None:
        print("  (d_out == d_in: no PCA baseline)")
    L_lmnn = (jnp.asarray(np.load(
        f"baselines/lmnn/lmnn_{args.dataset}_{model}_rank{args.lmnn_rank}.npy"),
        dtype=jnp.float32) if args.eval_LMNN else None)

    clust_full, clust_full_pred = _clustering_metrics_nmi(
        eval_emb, eval_lab, L_full, n_clusters=args.n_classes, nmi_average=args.nmi_average)
    clust_pca = clust_pca_pred = None
    if L_pca is not None:
        clust_pca, clust_pca_pred = _clustering_metrics_nmi(
            eval_emb, eval_lab, L_pca, n_clusters=args.n_classes, nmi_average=args.nmi_average)
    clust_lmnn = clust_lmnn_pred = None
    if L_lmnn is not None:
        clust_lmnn, clust_lmnn_pred = _clustering_metrics_nmi(
            eval_emb, eval_lab, L_lmnn, n_clusters=args.n_classes, nmi_average=args.nmi_average)

    prec_full_within_split_pq = retrieval_per_query(
        eval_emb, eval_lab, eval_emb, eval_lab, L_full, args.precision_max_k_within_split, "precision")
    map_full_within_split_pq = retrieval_per_query(
        eval_emb, eval_lab, eval_emb, eval_lab, L_full, args.map_max_k_within_split, "map")
    map_full_within_split_curve = map_full_within_split_pq.mean(axis=0)

    prec_pca_within_split_pq = map_pca_within_split_pq = map_pca_within_split_curve = None
    if L_pca is not None:
        prec_pca_within_split_pq = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L_pca, args.precision_max_k_within_split, "precision")
        map_pca_within_split_pq = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L_pca, args.map_max_k_within_split, "map")
        map_pca_within_split_curve = map_pca_within_split_pq.mean(axis=0)

    prec_lmnn_within_split_pq = map_lmnn_within_split_pq = map_lmnn_within_split_curve = None
    if L_lmnn is not None:
        prec_lmnn_within_split_pq = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L_lmnn, args.precision_max_k_within_split, "precision")
        map_lmnn_within_split_pq = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L_lmnn, args.map_max_k_within_split, "map")
        map_lmnn_within_split_curve = map_lmnn_within_split_pq.mean(axis=0)

    n_seed_paths = len(seed_paths)
    n_eval = eval_emb.shape[0]
    prec_within_split_pq_stack = np.empty(
        (n_seed_paths, n_eval, args.precision_max_k_within_split), dtype=np.float32)
    map_within_split_pq_stack = np.empty(
        (n_seed_paths, n_eval, args.map_max_k_within_split), dtype=np.float32)
    clust_seeds, clust_pred_seeds = [], []
    n_valid = 0
    for seed_path in seed_paths:
        L = np.load(seed_path)
        if L.shape != (d_out, d_in):
            print(f"  [Warning] Shape mismatch for {seed_path}: expected "
                  f"{(d_out, d_in)}, got {L.shape}. Skipping seed.")
            continue
        L = jnp.asarray(L, dtype=jnp.float32)
        prec_within_split_pq_stack[n_valid] = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L, args.precision_max_k_within_split, "precision")
        map_within_split_pq_stack[n_valid] = retrieval_per_query(
            eval_emb, eval_lab, eval_emb, eval_lab, L, args.map_max_k_within_split, "map")
        c_metrics, c_pred = _clustering_metrics_nmi(
            eval_emb, eval_lab, L, n_clusters=args.n_classes, nmi_average=args.nmi_average)
        clust_seeds.append(c_metrics)
        clust_pred_seeds.append(c_pred)
        n_valid += 1
        print(f"  [{os.path.basename(seed_path)}] done")

    if n_valid == 0:
        print(f"  [Warning] No valid seeds evaluated for {model}; skipping.")
        return
    if n_valid < n_seed_paths:
        prec_within_split_pq_stack = prec_within_split_pq_stack[:n_valid]
        map_within_split_pq_stack = map_within_split_pq_stack[:n_valid]

    prec_within_split_curve_per_seed = prec_within_split_pq_stack.mean(axis=1)
    prec_within_split_curve_mean = prec_within_split_curve_per_seed.mean(axis=0)
    prec_within_split_curve_std = prec_within_split_curve_per_seed.std(axis=0)

    map_within_split_curve_per_seed = map_within_split_pq_stack.mean(axis=1)
    map_within_split_curve_mean = map_within_split_curve_per_seed.mean(axis=0)
    map_within_split_curve_std = map_within_split_curve_per_seed.std(axis=0)

    ks_prec_within_split = list(range(1, args.precision_max_k_within_split + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_precision_within_split_curve.csv"), ks_prec_within_split,
        full_vals=prec_full_within_split_pq.mean(axis=0),
        pca_vals=(prec_pca_within_split_pq.mean(axis=0) if prec_pca_within_split_pq is not None else None),
        lmnn_vals=(prec_lmnn_within_split_pq.mean(axis=0) if prec_lmnn_within_split_pq is not None else None),
        learned_mean=prec_within_split_curve_mean, learned_std=prec_within_split_curve_std)

    ks_map_within_split = list(range(1, args.map_max_k_within_split + 1))
    _write_curve_csv(
        os.path.join(args.out_dir, f"{model}_map_within_split_curve.csv"), ks_map_within_split,
        full_vals=map_full_within_split_curve, pca_vals=map_pca_within_split_curve,
        lmnn_vals=map_lmnn_within_split_curve,
        learned_mean=map_within_split_curve_mean, learned_std=map_within_split_curve_std)

    print(f"  precision_within_split@{args.precision_max_k_within_split}: "
          f"{prec_within_split_curve_mean[-1]:.3%} (learned mean)")
    print(f"  MAP@{args.map_max_k_within_split} (within-split): "
          f"{map_within_split_curve_mean[-1]:.3%} (learned mean)")

    for k in args.map_at_k:
        if k <= args.map_max_k_within_split:
            idx = k - 1
            summary_rows.append(dict(
                model=model, metric="map_within_split", k=k,
                full_rank=map_full_within_split_curve[idx],
                pca=(map_pca_within_split_curve[idx] if map_pca_within_split_curve is not None else ""),
                lmnn=(map_lmnn_within_split_curve[idx] if map_lmnn_within_split_curve is not None else ""),
                learned_mean=map_within_split_curve_mean[idx], learned_std=map_within_split_curve_std[idx],
            ))
            print(f"  MAP@{k} (within-split): {map_within_split_curve_mean[idx]:.3%} +/- {map_within_split_curve_std[idx]:.3%}")
        else:
            print(f"  [Warning] --map_at_k {k} exceeds --map_max_k_within_split="
                  f"{args.map_max_k_within_split}; skipping in summary.")

    for metric_name in ("cluster_acc", "nmi", "ari"):
        learned_vals = np.array([c[metric_name] for c in clust_seeds])
        summary_rows.append(dict(
            model=model, metric=metric_name, k=args.n_classes,
            full_rank=clust_full[metric_name],
            pca=(clust_pca[metric_name] if clust_pca is not None else ""),
            lmnn=(clust_lmnn[metric_name] if clust_lmnn is not None else ""),
            learned_mean=learned_vals.mean(), learned_std=learned_vals.std(),
        ))
        print(f"  {metric_name}: {learned_vals.mean():.3%} +/- {learned_vals.std():.3%}")

    if args.bootstrap:
        eval_lab_arr = np.asarray(eval_lab)
        _fb = lambda x: x if bootstrap_full else None

        linear_metrics = dict(
            precision_within_split=dict(pq_stack=prec_within_split_pq_stack, full=_fb(prec_full_within_split_pq),
                                         pca=prec_pca_within_split_pq, lmnn=prec_lmnn_within_split_pq, has_k=True),
            map_within_split=dict(pq_stack=map_within_split_pq_stack, full=_fb(map_full_within_split_pq),
                                   pca=map_pca_within_split_pq, lmnn=map_lmnn_within_split_pq, has_k=True),
        )

        n_clusters = args.n_classes
        clust_pred_stack = np.stack(clust_pred_seeds, axis=0)

        # exhaustive K! perms vs frozen full-data match; cutoff rationale in
        # eval_learned_metric._process_model
        if math.factorial(n_clusters) <= 40320:  # <= 8!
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
            cluster_acc=dict(seed_preds=clust_pred_stack, full=_fb(clust_full_pred),
                              pca=clust_pca_pred, lmnn=clust_lmnn_pred,
                              point_stat_fn=lambda pred, y: _cluster_acc_stat(pred, y, n_clusters),
                              stat_for_pred=_cluster_acc_stat_for_pred),
            nmi=dict(seed_preds=clust_pred_stack, full=_fb(clust_full_pred),
                     pca=clust_pca_pred, lmnn=clust_lmnn_pred,
                     point_stat_fn=lambda pred, y: nmi_point_fn(y, pred),
                     stat_for_pred=lambda pred: nmi_fn),
            ari=dict(seed_preds=clust_pred_stack, full=_fb(clust_full_pred),
                     pca=clust_pca_pred, lmnn=clust_lmnn_pred,
                     point_stat_fn=lambda pred, y: adjusted_rand_score(y, pred),
                     stat_for_pred=lambda pred: _ari_from_contingency),
        )

        _bootstrap_all_ci(model, args, eval_lab_arr, linear_metrics, contingency_metrics, backend_info)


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
    parser.add_argument("--nmi_average", default="arithmetic",
        choices=["arithmetic", "geometric", "min", "max"],
        help="NMI normalizer (sklearn's average_method).")
    parser.add_argument("--precision_max_k_within_split", type=int, default=None,
        help="Evaluate within-split (eval->eval, self-excluded) precision@k for every "
             "integer k in [1, precision_max_k_within_split]. Must be <= len(eval) - 1.")
    parser.add_argument("--map_max_k_within_split", type=int, default=None,
        help="Evaluate within-split (eval->eval, self-excluded) MAP@k for every integer "
             "k in [1, map_max_k_within_split]. Must be <= len(eval) - 1.")
    parser.add_argument("--map_at_k", type=int, nargs="+",
        default=[1, 5, 10, 50, 100, 1000, 1899],
        help="Checkpoint k value(s) (must each be <= map_max_k_within_split) also "
             "reported as individual rows in summary_metrics.csv.")
    parser.add_argument("--out_dir", required=True,
        help="Directory to write output CSVs.")
    parser.add_argument("--summary_csv", type=str, default=None,
        help="Path to write summary_metrics.csv. Defaults to <out_dir>/summary_metrics.csv.")
    parser.add_argument("--eval_LMNN", action="store_true",
        help="Also evaluate the cached LMNN baseline. Requires --lmnn_rank.")
    parser.add_argument("--lmnn_rank", type=int, default=None,
        help="Rank of the cached LMNN baseline to load (must match the "
             "--rank used with src/lmnn_gpu_precompute.py).")
    parser.add_argument("--bootstrap", action="store_true",
        help="Also compute two-level paired bootstrap confidence intervals for "
             "precision_within_split/map_within_split at every evaluated k by default "
             "(or only k values explicitly selected with --bootstrap_k), plus "
             "cluster_acc/nmi/ari. Writes "
             "{model}_bootstrap_ci.csv per model.")
    parser.add_argument("--n_bootstrap", type=int, default=5000,
        help="Number of bootstrap replicates. Only used with --bootstrap.")
    parser.add_argument("--bootstrap_seed", type=int, default=2026,
        help="RNG seed for the bootstrap resampling. Independent of the training seeds "
             "0-4 used to produce the {model}_seed*.npy files. Only used with --bootstrap.")
    parser.add_argument("--ci", type=float, default=0.95,
        help="Confidence level (e.g. 0.95 for a 95%% CI). Only used with --bootstrap.")
    parser.add_argument("--bootstrap_k", type=int, nargs="+", default=None,
        help="Optional k value(s) to bootstrap CIs for. When omitted, CIs are computed "
             "for every evaluated k. Only used with --bootstrap.")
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

    args = parser.parse_args()
    if args.bootstrap_k is not None and any(k < 1 for k in args.bootstrap_k):
        parser.error("--bootstrap_k values must be positive integers")
    if args.eval_LMNN and args.lmnn_rank is None:
        parser.error("--eval_LMNN requires --lmnn_rank")
    if args.bootstrap_block_k < 1:
        parser.error("--bootstrap_block_k must be a positive integer")
    if args.bootstrap_block_b < 0:
        parser.error("--bootstrap_block_b must be >= 0 (0 = auto)")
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
