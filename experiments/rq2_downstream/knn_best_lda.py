#!/usr/bin/env python
"""Peak kNN accuracy for learned metrics vs Fisher LDA (rank n_classes - 1).

Companion to eval_knn.py for the LDA baseline, since eval_learned_metric_lda.py does not
write a peak-kNN file (added LDA later, long story). Uses the same k* selection and
paired bootstrap design as eval_knn.py, with three differences:

  - k* is read from the learned_mean and lda columns of {model}_knn_curve.csv under
    --curve_dir (default: --out_dir); exits if either exceeds --knn_max_k.
  - LDA is loaded from baselines/lda/lda_{dataset}_{model}_rank{n_classes - 1}.npy and
    bootstrapped regardless of d_out.
  - The bootstrap runs on CPU in NumPy (there is no --bootstrap_backend flag).

For the same --bootstrap_seed, --n_bootstrap, evaluation split and seeds, draws match
eval_knn.py (and the per-k kNN bootstrap in eval_learned_metric.py and
eval_learned_metric_lda.py).

Writes {out_dir}/{model}_knn_best_k.csv in eval_knn.py's schema, with quantity in
{learned, lda, delta_lda} (delta_lda = learned minus lda). Run from the repo root.

Example:
  python experiments/rq2_downstream/knn_best_lda.py \\
    --dataset ag_news --n_classes 4 --models glove \\ --metrics_dir
    outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics \\ --out_dir
    outputs/rq2_downstream/ag_news/d_out64/lda --knn_max_k 1000
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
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

_CSV_TOL = 1e-6  # recomputed accuracy vs the curve csv; larger means a different run


def _best_from_curve(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ks = np.array([int(r["k"]) for r in rows])
    out = {}
    for lab, col in (("learned", "learned_mean"), ("lda", "lda")):
        v = np.array([float(r[col]) for r in rows])
        i = int(np.argmax(v))
        out[lab] = dict(k=int(ks[i]), acc=float(v[i]))
    return out


def _process_model(model, args):
    dir_name, _ = MODEL_REGISTRY[model]
    base = f"embeddings/{args.dataset}/{dir_name}"
    seed_paths = _find_seed_paths(args.metrics_dir, model)
    if not seed_paths:
        print(
            f"\n[Warning] No {model}_seed*.npy found under {args.metrics_dir}; skipping."
        )
        return
    curve_dir = args.curve_dir or args.out_dir
    best = _best_from_curve(os.path.join(curve_dir, f"{model}_knn_curve.csv"))
    k_l, k_b = best["learned"]["k"], best["lda"]["k"]
    if max(k_l, k_b) > args.knn_max_k:
        raise SystemExit(
            f"{model}: best k {max(k_l, k_b)} > --knn_max_k {args.knn_max_k}"
        )
    print(
        f"\n{'=' * 72}\n  MODEL  {model}  ({len(seed_paths)} seeds)  best k: learned={k_l} lda={k_b}\n{'=' * 72}"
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

    L_lda = jnp.asarray(
        np.load(
            f"baselines/lda/lda_{args.dataset}_{model}_rank{args.n_classes - 1}.npy"
        ),
        dtype=jnp.float32,
    )
    t0 = time.time()
    lda_col = knn_correct_per_query(
        train_emb, train_lab, eval_emb, eval_lab, L_lda, k_b, n_classes=args.n_classes
    )[:, k_b - 1]
    print(f"  [lda] done ({format_duration(time.time() - t0)})")

    L0 = np.load(seed_paths[0])
    d_out = L0.shape[0]
    cols = []
    for p in seed_paths:
        L = np.load(p)
        if L.shape != L0.shape:
            print(
                f"  [Warning] Shape mismatch for {p}: expected {L0.shape}, got {L.shape}. Skipping seed."
            )
            continue
        t0 = time.time()
        pq = knn_correct_per_query(
            train_emb,
            train_lab,
            eval_emb,
            eval_lab,
            jnp.asarray(L, dtype=jnp.float32),
            k_l,
            n_classes=args.n_classes,
        )
        cols.append(pq[:, k_l - 1])
        print(f"  [{os.path.basename(p)}] done ({format_duration(time.time() - t0)})")
    if not cols:
        print(f"  [Warning] No valid seeds for {model}; skipping.")
        return
    learned_cols = np.stack(cols)  # (S, N) correctness at k_l
    n_seeds = learned_cols.shape[0]

    points = {
        "learned": float(learned_cols.mean(dtype=np.float64)),
        "lda": float(lda_col.mean(dtype=np.float64)),
    }
    for lab in ("learned", "lda"):
        if abs(points[lab] - best[lab]["acc"]) > _CSV_TOL:
            print(
                f"  [Warning] {lab}@k={best[lab]['k']}: recomputed {points[lab]:.6f} vs curve csv "
                f"{best[lab]['acc']:.6f}; is --curve_dir the same run as --metrics_dir?"
            )

    # same seed + helper as eval_knn.py, so the learned row matches it replicate for replicate
    class_indices = _stratified_indices(eval_lab)
    rng = np.random.default_rng(args.bootstrap_seed)
    seed_w, query_w = _bootstrap_curve_weights(
        n_seeds, class_indices, args.n_bootstrap, rng
    )
    learned_reps = np.zeros(args.n_bootstrap, dtype=np.float64)
    for s in range(n_seeds):  # same arithmetic as _bootstrap_curve_block
        learned_reps += seed_w[:, s] * (query_w @ learned_cols[s])
    lda_reps = query_w @ lda_col

    def _row(quantity, k_learned, k_baseline, point, reps):
        lo, hi = (float(x) for x in _percentile_ci(reps, args.ci))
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

    out_rows = [
        _row("learned", k_l, "", points["learned"], learned_reps),
        _row("lda", "", k_b, points["lda"], lda_reps),
        _row(
            "delta_lda",
            k_l,
            k_b,
            points["learned"] - points["lda"],
            learned_reps - lda_reps,
        ),
    ]
    for r in out_rows:
        print(
            f"  {r['quantity']:<10s} k_learned={str(r['k_learned']):>4s} k_baseline={str(r['k_baseline']):>4s}  "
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
    parser.add_argument(
        "--metrics_dir", required=True, help="dir with {model}_seed*.npy"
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
    parser.add_argument(
        "--curve_dir",
        default=None,
        help="dir with {model}_knn_curve.csv (k,lda,learned_mean,...); default --out_dir",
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
