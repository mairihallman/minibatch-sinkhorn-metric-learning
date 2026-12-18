#!/usr/bin/env python
"""Peak kNN accuracy for learned metrics vs identity, PCA and LMNN.

Each method is evaluated at its own best k (k*), taken from {model}_knn_curve.csv under
--curve_dir. eval_learned_metric.py also writes a peak-kNN file with bootstrap_seed + 1;
this script uses --bootstrap_seed directly and writes the CSV format shared with
knn_best_lda.py and knn_best_ot_role_mmd.py.

For learned_mean and each non-blank baseline column (full_rank, pca, lmnn) in the curve
CSV, k* is the k with the highest accuracy (smallest k on ties). Per-query kNN
correctness is recomputed up to max(k*) because the curve CSV only holds means; any
difference above 1e-5 prints a warning. Any lda column is ignored. If a baseline is in
the CSV without a loaded matrix, or vice versa, it is dropped with a warning.

Confidence intervals use the same two-level, class-stratified paired bootstrap as
eval_learned_metric.py. Each replicate resamples the training seeds with replacement and
resamples evaluation queries with replacement within each class, keeping class sizes
fixed. One draw is shared by every method, so differences are paired even at different
k. k* is held fixed in every replicate, so intervals are conditional on k*. For the same
--bootstrap_seed, --n_bootstrap, evaluation split and seeds, the draws match the per-k
kNN bootstrap in eval_learned_metric.py (which draws kNN first).

Writes {out_dir}/{model}_knn_best_k.csv with columns:
  model,d_out,quantity,k_learned,k_baseline,point_estimate,ci_lower,ci_upper,
  n_seeds,n_bootstrap,bootstrap_seed,ci_level
where quantity is learned, each included baseline (full, pca, lmnn), or delta_<baseline>
(learned minus baseline). learned rows fill k_learned only, baseline rows fill
k_baseline only, and delta rows fill both. When d_out != d_in, full and delta_full leave
the CI columns blank; pca (when d_out < d_in) and lmnn (with --eval_LMNN) are
bootstrapped whenever present. Run from the repo root.

Example:
  python experiments/rq2_downstream/eval_knn.py \\
    --dataset ag_news --n_classes 4 --models glove \\
    --metrics_dir outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics \\
    --curve_dir outputs/rq2_downstream/ag_news/d_out64 \\
    --out_dir outputs/rq2_downstream/ag_news/d_out64/knn \\
    --eval_LMNN --lmnn_rank 64
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metric_learning import (  # noqa: E402
    load_subset_pooled,
    knn_correct_per_query,
    pca_projection,
    format_duration,
    get_max_memory_mb,
)
from eval_learned_metric import (  # noqa: E402
    MODEL_REGISTRY,
    _find_seed_paths,
    _stratified_indices,
    _bootstrap_curve_weights,
    _bootstrap_curve_block,
    _bootstrap_curve_block_gpu,
    _auto_block_b,
    _resolve_bootstrap_backend,
    _percentile_ci,
)

_CURVE_COLS = dict(learned="learned_mean", full="full_rank", pca="pca", lmnn="lmnn")
_CSV_TOL = 1e-5  # curve csv is float32 text, recomputed point estimates should match it to this


def _best_k_from_curve(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ks = np.array([int(r["k"]) for r in rows])
    best = {}
    for label, col in _CURVE_COLS.items():
        if rows[0][col] == "":
            continue
        vals = np.array([float(r[col]) for r in rows])
        i = int(np.argmax(vals))  # first max, so smallest k on ties
        best[label] = dict(k=int(ks[i]), acc=float(vals[i]))
    return best


def _process_model(model, args, backend_info):
    dir_name, _ = MODEL_REGISTRY[model]
    base = f"embeddings/{args.dataset}/{dir_name}"
    train_path = f"{base}/train.npz"
    eval_path = f"{base}/{args.split}.npz"

    curve_path = os.path.join(args.curve_dir, f"{model}_knn_curve.csv")
    if not os.path.exists(curve_path):
        raise SystemExit(f"{curve_path} not found; run eval_learned_metric.py first "
                         f"(k* is read from it, never recomputed here).")
    best = _best_k_from_curve(curve_path)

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

    L0 = np.load(seed_paths[0])
    d_out, d_in = L0.shape
    print(f"  L shape: {L0.shape}  (d_out={d_out}, d_in={d_in})")

    bootstrap_full = (d_out == d_in)
    Ls = {"full": jnp.eye(d_in, dtype=jnp.float32)}
    if d_out < d_in:
        Ls["pca"] = pca_projection(train_emb, d_out)
    if args.eval_LMNN:
        lmnn_path = os.path.join(
            args.lmnn_dir, f"lmnn_{args.dataset}_{model}_rank{args.lmnn_rank}.npy")
        L_lmnn = np.load(lmnn_path)
        if L_lmnn.shape != (d_out, d_in):
            raise SystemExit(f"{lmnn_path}: expected {(d_out, d_in)}, got {L_lmnn.shape}")
        Ls["lmnn"] = jnp.asarray(L_lmnn, dtype=jnp.float32)

    # the csv and the baselines we can actually build have to agree on who's present
    for lab in [b for b in best if b != "learned" and b not in Ls]:
        print(f"  [Warning] {curve_path} has a {lab} column but no {lab} baseline "
              f"was loaded (d_out={d_out}, --eval_LMNN={args.eval_LMNN}); dropping {lab}.")
        del best[lab]
    for lab in [b for b in Ls if b not in best]:
        print(f"  [Warning] {lab} baseline loaded but {curve_path} has no {lab} "
              f"column; dropping {lab}.")
        del Ls[lab]

    ks_needed = sorted({v["k"] for v in best.values()})
    col = {k: j for j, k in enumerate(ks_needed)}
    max_k = ks_needed[-1]
    for lab, v in best.items():
        print(f"  k*[{lab}] = {v['k']}  (curve csv acc {v['acc']:.4%})")

    def _knn_cols(L):
        pq = knn_correct_per_query(
            train_emb, train_lab, eval_emb, eval_lab, L, max_k, n_classes=args.n_classes)
        return np.ascontiguousarray(pq[:, [k - 1 for k in ks_needed]])  # (N, n_k*)

    base_pq = {lab: _knn_cols(L) for lab, L in Ls.items()}

    seed_cols = []
    for seed_path in seed_paths:
        L = np.load(seed_path)
        if L.shape != (d_out, d_in):
            print(f"  [Warning] Shape mismatch for {seed_path}: expected "
                  f"{(d_out, d_in)}, got {L.shape}. Skipping seed.")
            continue
        seed_cols.append(_knn_cols(jnp.asarray(L, dtype=jnp.float32)))
        print(f"  [{os.path.basename(seed_path)}] done")
    if not seed_cols:
        print(f"  [Warning] No valid seeds evaluated for {model}; skipping.")
        return
    pq_stack = np.stack(seed_cols, axis=0)  # (S, N, n_k*)
    n_seeds = pq_stack.shape[0]

    points = {"learned": float(pq_stack[..., col[best["learned"]["k"]]].mean(dtype=np.float64))}
    for lab in Ls:
        points[lab] = float(base_pq[lab][:, col[best[lab]["k"]]].mean(dtype=np.float64))
    for lab, p in points.items():
        if abs(p - best[lab]["acc"]) > _CSV_TOL:
            print(f"  [Warning] {lab}@k={best[lab]['k']}: recomputed {p:.6f} vs curve csv "
                  f"{best[lab]['acc']:.6f}; is --curve_dir the same run as --metrics_dir?")

    # one draw for everything, incl. both k's inside a delta -- a second design per
    # method would unpair learned and baseline and inflate the delta CI
    eval_lab_arr = np.asarray(eval_lab)
    class_indices = _stratified_indices(eval_lab_arr)
    rng = np.random.default_rng(args.bootstrap_seed)
    seed_w, query_w = _bootstrap_curve_weights(n_seeds, class_indices, args.n_bootstrap, rng)

    boot_baselines = [(lab, base_pq[lab]) for lab in Ls if lab != "full" or bootstrap_full]
    k_idx = np.arange(len(ks_needed))
    t0 = time.time()
    if backend_info["backend"] == "gpu":
        timers = {"transfer": 0.0, "compile": 0.0, "compute": 0.0}
        block_b = backend_info["block_b"] or _auto_block_b(
            args.n_bootstrap, query_w.shape[1], n_seeds + len(boot_baselines), len(ks_needed))
        learned_reps, base_reps = _bootstrap_curve_block_gpu(
            pq_stack, boot_baselines, jax.device_put(seed_w), jax.device_put(query_w),
            k_idx, len(ks_needed), block_b, timers)
    else:
        learned_reps, base_reps = _bootstrap_curve_block(
            pq_stack, boot_baselines, seed_w, query_w, k_idx)
    print(f"  [bootstrap] {args.n_bootstrap} reps x ({n_seeds} seeds + "
          f"{len(boot_baselines)} baselines) | {time.time() - t0:.1f}s")

    def _row(quantity, k_learned, k_baseline, point, reps):
        lo = hi = ""
        if reps is not None:
            lo, hi = (float(x) for x in _percentile_ci(reps, args.ci))
        return dict(model=model, d_out=d_out, quantity=quantity,
                    k_learned=k_learned, k_baseline=k_baseline, point_estimate=point,
                    ci_lower=lo, ci_upper=hi, n_seeds=n_seeds,
                    n_bootstrap=args.n_bootstrap, bootstrap_seed=args.bootstrap_seed,
                    ci_level=args.ci)

    k_l = best["learned"]["k"]
    learned_col = learned_reps[:, col[k_l]]
    out_rows = [_row("learned", k_l, "", points["learned"], learned_col)]
    for lab in Ls:
        k_b = best[lab]["k"]
        in_boot = lab in base_reps
        out_rows.append(_row(lab, "", k_b, points[lab],
                             base_reps[lab][:, col[k_b]] if in_boot else None))
    for lab in Ls:
        k_b = best[lab]["k"]
        delta_reps = (learned_col - base_reps[lab][:, col[k_b]]) if lab in base_reps else None
        out_rows.append(_row(f"delta_{lab}", k_l, k_b, points["learned"] - points[lab],
                             delta_reps))

    for r in out_rows:
        ci = (f"CI[{args.ci:.0%}]=({r['ci_lower']:+.4f}, {r['ci_upper']:+.4f})"
              if r["ci_lower"] != "" else "(no CI)")
        print(f"  {r['quantity']:<11s} k_learned={str(r['k_learned']):>4s} "
              f"k_baseline={str(r['k_baseline']):>4s}  {r['point_estimate']:+.4f}  {ci}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{model}_knn_best_k.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"  wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _all_models = list(MODEL_REGISTRY.keys())
    parser.add_argument("--models", nargs="+", default=_all_models,
        choices=_all_models, metavar="MODEL",
        help=f"Which model(s) to evaluate. Any subset of: {_all_models}.")
    parser.add_argument("--dataset", default="ag_news")
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--metrics_dir", required=True,
        help="Directory containing {model}_seed*.npy learned L matrices.")
    parser.add_argument("--curve_dir", required=True,
        help="Directory with the {model}_knn_curve.csv files from eval_learned_metric.py "
             "(k* is read from these).")
    parser.add_argument("--out_dir", required=True,
        help="Directory to write {model}_knn_best_k.csv.")
    parser.add_argument("--eval_LMNN", action="store_true",
        help="Also compare against the cached LMNN baseline. Requires --lmnn_rank.")
    parser.add_argument("--lmnn_rank", type=int, default=None,
        help="Rank of the cached LMNN baseline to load (0 = full rank).")
    parser.add_argument("--lmnn_dir", default="baselines/lmnn")
    parser.add_argument("--n_bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap_seed", type=int, default=2026,
        help="RNG seed for the bootstrap; unrelated to the training seeds.")
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--bootstrap_backend", choices=["auto", "gpu", "cpu"], default="auto",
        help="Where the bootstrap matmuls run; same semantics as eval_learned_metric.py.")
    parser.add_argument("--bootstrap_block_b", type=int, default=0,
        help="Bootstrap replicates per GPU block; 0 picks automatically.")

    args = parser.parse_args()
    if args.eval_LMNN and args.lmnn_rank is None:
        parser.error("--eval_LMNN requires --lmnn_rank")
    if args.bootstrap_block_b < 0:
        parser.error("--bootstrap_block_b must be >= 0 (0 = auto)")
    args.bootstrap_block_k = 4  # only used by the backend printout; at most 4 distinct k*

    t_start = time.time()
    backend_info = _resolve_bootstrap_backend(args)
    for model in args.models:
        _process_model(model, args, backend_info)

    print(f"\n  Time: {format_duration(time.time() - t_start)}  |  "
          f"Peak RSS: {get_max_memory_mb():.1f} MB")


if __name__ == "__main__":
    main()
