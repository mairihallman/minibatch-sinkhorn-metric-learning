#!/usr/bin/env python
"""Peak kNN accuracy for OT (Sinkhorn) vs the linear kernel and Gaussian kernel.

Companion to eval_knn.py for the kernel-objective comparison. Uses the same k* selection
and paired bootstrap design as eval_knn.py, with three differences:

  - k* is read from {curve_dir}/{model}_knn_curve.csv written by eval_mmd.py:
    sinkhorn_mean for OT, centroid_mean for the linear kernel, and learned_mean for the
    Gaussian kernel. Exits if any k* exceeds --knn_max_k.
  - All three objectives have per-seed matrices paired by seed index, so each replicate
    applies the same seed and query draws to all three. The three directories must have
    the same seed indices and matrix shape (exits otherwise).
  - The bootstrap runs on CPU in NumPy (there is no --bootstrap_backend flag).

For the same --bootstrap_seed, --n_bootstrap, evaluation split and seeds, draws match
eval_knn.py and the per-k kNN bootstrap in eval_mmd.py (which draws kNN first).

Differences are OT minus the kernel objective (delta_linear = OT minus linear kernel,
delta_gaussian = OT minus Gaussian kernel). eval_mmd.py uses the opposite sign because I
forgot.

Writes {out_dir}/{model}_knn_best_k.csv in eval_knn.py's schema, with OT in the learned
row and quantity in {learned, linear, gaussian, delta_linear, delta_gaussian}. Run from
repo root.

Example:
  python experiments/rq2_downstream/knn_best_ot_role_mmd.py \\
    --dataset ag_news --n_classes 4 --models glove \\ --sinkhorn_metrics_dir
    outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics \\ --linear_metrics_dir
    outputs/rq1_rq2/mean/ag_news/d_out64/saved_metrics \\ --gaussian_metrics_dir
    outputs/rq1_rq2/mmd/ag_news/d_out64/saved_metrics \\ --curve_dir
    outputs/rq2_downstream/ag_news/d_out64/gaussian \\ --out_dir
    outputs/rq2_downstream/ag_news/d_out64/knn_kernels
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
import re
import sys
import time

import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from eval_learned_metric import (
    MODEL_REGISTRY,
    _bootstrap_curve_weights,
    _find_seed_paths,
    _percentile_ci,
    _stratified_indices,
)
from metric_learning import format_duration, knn_correct_per_query, load_subset_pooled

_CSV_TOL = 1e-5  # curve csv is float32 text
ARMS = ("learned", "linear", "gaussian")  # learned = sinkhorn
_CURVE_COLS = dict(
    learned="sinkhorn_mean", linear="centroid_mean", gaussian="learned_mean"
)


def _best_from_curve(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ks = np.array([int(r["k"]) for r in rows])
    out = {}
    for arm, col in _CURVE_COLS.items():
        v = np.array([float(r[col]) for r in rows])
        i = int(np.argmax(v))  # first max, so smallest k on ties
        out[arm] = dict(k=int(ks[i]), acc=float(v[i]))
    return out


def _seed_map(metrics_dir, model):
    return {
        int(re.search(r"_seed(\d+)\.npy$", os.path.basename(p)).group(1)): p
        for p in _find_seed_paths(metrics_dir, model)
    }


def _process_model(model, args):
    dir_name, _ = MODEL_REGISTRY[model]
    base = f"embeddings/{args.dataset}/{dir_name}"
    dirs = dict(
        learned=args.sinkhorn_metrics_dir,
        linear=args.linear_metrics_dir,
        gaussian=args.gaussian_metrics_dir,
    )
    paths = {arm: _seed_map(d, model) for arm, d in dirs.items()}
    if not paths["learned"]:
        print(
            f"\n[Warning] No {model}_seed*.npy found under {args.sinkhorn_metrics_dir}; skipping."
        )
        return
    for arm in ARMS[1:]:
        if set(paths[arm]) != set(
            paths["learned"]
        ):  # pairing is by seed index, breaks otherwise
            raise SystemExit(
                f"{model}: seed sets differ, sinkhorn={sorted(paths['learned'])} {arm}={sorted(paths[arm])}"
            )
    seeds = sorted(paths["learned"])

    best = _best_from_curve(os.path.join(args.curve_dir, f"{model}_knn_curve.csv"))
    if max(b["k"] for b in best.values()) > args.knn_max_k:
        raise SystemExit(
            f"{model}: best k {max(b['k'] for b in best.values())} > --knn_max_k {args.knn_max_k}"
        )
    print(
        f"\n{'=' * 72}\n  MODEL  {model}  ({len(seeds)} seeds)  best k: "
        + " ".join(f"{a}={best[a]['k']}" for a in ARMS)
        + f"\n{'=' * 72}"
    )

    train_emb, train_lab, _ = load_subset_pooled(
        f"{base}/train.npz", n_per_class=None, n_classes=args.n_classes
    )
    if args.split == "train":
        # has to be the same object, otherwise knn_correct_per_query counts each query as its own neighbour
        eval_emb, eval_lab = train_emb, train_lab
    else:
        eval_emb, eval_lab, _ = load_subset_pooled(
            f"{base}/{args.split}.npz", n_per_class=None, n_classes=args.n_classes
        )
    eval_lab = np.asarray(eval_lab)

    shape = np.load(paths["learned"][seeds[0]]).shape
    cols = {}
    for arm in ARMS:
        k = best[arm]["k"]
        cs = []
        for s in seeds:
            L = np.load(paths[arm][s])
            if L.shape != shape:
                raise SystemExit(
                    f"shape mismatch for {paths[arm][s]}: expected {shape}, got {L.shape}"
                )
            t0 = time.time()
            pq = knn_correct_per_query(
                train_emb,
                train_lab,
                eval_emb,
                eval_lab,
                jnp.asarray(L, dtype=jnp.float32),
                k,
                n_classes=args.n_classes,
            )
            cs.append(np.asarray(pq[:, k - 1]))
            print(
                f"  [{arm} {os.path.basename(paths[arm][s])} @k={k}] done ({format_duration(time.time() - t0)})"
            )
        cols[arm] = np.stack(cs)  # (S, N) correctness at this arm's k*
    n_seeds = len(seeds)

    points = {arm: float(cols[arm].mean(dtype=np.float64)) for arm in ARMS}
    for arm in ARMS:
        if abs(points[arm] - best[arm]["acc"]) > _CSV_TOL:
            print(
                f"  [Warning] {arm}@k={best[arm]['k']}: recomputed {points[arm]:.6f} vs curve csv "
                f"{best[arm]['acc']:.6f}; is --curve_dir the same run as the metrics dirs?"
            )

    class_indices = _stratified_indices(eval_lab)
    rng = np.random.default_rng(args.bootstrap_seed)
    seed_w, query_w = _bootstrap_curve_weights(
        n_seeds, class_indices, args.n_bootstrap, rng
    )
    reps = {}
    for arm in ARMS:  # same arithmetic as _bootstrap_curve_block
        reps[arm] = np.zeros(args.n_bootstrap, dtype=np.float64)
        for s in range(n_seeds):
            reps[arm] += seed_w[:, s] * (query_w @ cols[arm][s])

    d_out = shape[0]

    def _row(quantity, k_learned, k_baseline, point, r):
        lo, hi = (float(x) for x in _percentile_ci(r, args.ci))
        return dict(
            model=model,
            d_out=d_out,
            quantity=quantity,
            k_learned=k_learned,
            k_baseline=k_baseline,
            point_estimate=point,
            ci_lower=lo,
            ci_upper=hi,
            n_seeds=n_seeds,
            n_bootstrap=args.n_bootstrap,
            bootstrap_seed=args.bootstrap_seed,
            ci_level=args.ci,
        )

    k_l = best["learned"]["k"]
    out_rows = [_row("learned", k_l, "", points["learned"], reps["learned"])]
    out_rows += [
        _row(arm, "", best[arm]["k"], points[arm], reps[arm]) for arm in ARMS[1:]
    ]
    out_rows += [
        _row(
            f"delta_{arm}",
            k_l,
            best[arm]["k"],
            points["learned"] - points[arm],
            reps["learned"] - reps[arm],
        )
        for arm in ARMS[1:]
    ]
    for r in out_rows:
        print(
            f"  {r['quantity']:<14s} k_learned={str(r['k_learned']):>4s} k_baseline={str(r['k_baseline']):>4s}  "
            f"{r['point_estimate']:+.4f}  CI[{args.ci:.0%}]=({r['ci_lower']:+.4f}, {r['ci_upper']:+.4f})"
        )
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{model}_knn_best_k.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"  wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    models = list(MODEL_REGISTRY)
    parser.add_argument(
        "--models", nargs="+", default=models, choices=models, metavar="MODEL"
    )
    parser.add_argument("--sinkhorn_metrics_dir", required=True)
    parser.add_argument(
        "--linear_metrics_dir", required=True, help="batch-centroid runs"
    )
    parser.add_argument(
        "--gaussian_metrics_dir", required=True, help="Gaussian MMD runs"
    )
    parser.add_argument(
        "--curve_dir",
        required=True,
        help="eval_mmd.py output dir with {model}_knn_curve.csv",
    )
    parser.add_argument("--dataset", default="ag_news")
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument(
        "--knn_max_k",
        type=int,
        default=1000,
        help="sanity bound on the best ks read from the curve csv",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap_seed", type=int, default=2026)
    parser.add_argument("--ci", type=float, default=0.95)
    args = parser.parse_args()
    for model in args.models:
        _process_model(model, args)


if __name__ == "__main__":
    main()
