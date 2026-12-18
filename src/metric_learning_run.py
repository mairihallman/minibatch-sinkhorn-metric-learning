import gc
import os
import jax
import time
import argparse
from metric_learning import *

# arg name -> (embeddings subdir, d_in)
MODEL_REGISTRY = {
    "word2vec":  ("word2vec",         300),
    "glove":     ("glove",            300),
    "fasttext":  ("fasttext",         300),
    "mpnet":     ("all-mpnet-base-v2", 768),
    "bge":      ("bge-large-en-v1.5", 1024),
}

if __name__ == "__main__":
    print(f"JAX devices: {jax.devices()}")
    t_start = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_passes",      type=int,   default=10,
        help="Training budget, in passes over the training split (4*batch_size "
             "examples consumed per update: two disjoint batches from each of "
             "two classes). Converted internally to an applied-update count; "
             "see run_experiment.")
    parser.add_argument("--batch_size",    type=int,   default=128)
    parser.add_argument("--lr",            type=float, default=0.01)
    parser.add_argument("--epsilon",       type=float, default=0.05,
        help="Sinkhorn regularization (default for all models).")
    parser.add_argument("--reg_lambda",    type=float, default=0.01,
        help="Regularization lambda (default for all models).")
    parser.add_argument("--within_floor",  type=float, default=1e-6,
        help="Absolute floor on the within-class Sinkhorn divergence before the "
             "log in the contrastive loss (default for all models). Effective "
             "floor is always max(within_floor, _DIVERGENCE_FLOOR=1e-6).")
    parser.add_argument("--val_repeats", type=int, default=4,
        help="Number of independent repeats in the fixed validation Sinkhorn-divergence "
             "bank used for the 'loss' selection criterion. Ignored when --val_by precision. "
             ">= 1. Cost is linear: "
             "3*val_repeats*(2P+K) Sinkhorn solves per checkpoint, P=n_classes*(n_classes-1)/2. "
             "See run_experiment's val_repeats docstring in metric_learning.py.")
    parser.add_argument("--n_classes",     type=int,   default=4)
    parser.add_argument("--dataset",       type=str,   default="ag_news",
        help="Dataset subdir under embeddings/, e.g. 'ag_news' or 'dbpedia_14'")
    parser.add_argument("--eval_frac", type=float, default=0.1,
        help="Fraction of training data held out as val set for logging and checkpoint selection.")
    parser.add_argument("--max_iter",      type=int,   default=100,
        help="Sinkhorn max iterations.")
    parser.add_argument("--precision_at_k", type=int, nargs="+", default=[100],
        help="k value(s) for the post-training precision@k report. Multiple values are "
             "allowed (e.g. --precision_at_k 5 10 20) and each is reported as a separate "
             "block. 0 = R-precision: resolved against the FINAL evaluation pool (the test "
             "split, or the validation split when no test data is available -- see "
             "--eval_frac/_load_test below), self-excluded (same-pool retrieval): "
             "R = max(1, min_c n_c - 1). See resolve_precision_ks in metric_learning.py.")
    parser.add_argument("--n_seeds",       type=int,   default=5,
        help="Number of independent training seeds. n_seeds < 5 gives df < 4 for "
             "the reported 95%% t-interval over seed-level paired deltas, too unstable to "
             "support an inferential claim (a warning is printed); n_seeds < 2 makes the "
             "interval inestimable (NaN). 5 matches production compute; doubling to 10 "
             "narrows the interval ~43%% at 2x the training cost -- raise it deliberately, "
             "not by default.")
    parser.add_argument("--split_seed", type=int, default=None,
        help="Seed for the train/val stratified split (and therefore the PCA init/anchor). "
             "Default (unset): equals each run's own seed=, so seed-to-seed spread mixes "
             "split variability with algorithmic variability. Pass a fixed int to freeze the "
             "split across every seed in a multi-seed run and isolate purely algorithmic "
             "(optimizer/Sinkhorn/batch-order) variability -- see run_experiment_multi_seed.")
    parser.add_argument("--diag_seed", type=int, default=None,
        help="Seed for the fixed training-split diagnostic / validation-loss batches. "
             "Default (unset): equals each run's own seed=.")
    parser.add_argument("--batch_seed", type=int, default=None,
        help="Seed for per-update training batch draws. Default (unset): equals each run's "
             "own seed=.")
    parser.add_argument("--d_out",         type=int,   default=0,
        help="Output dimension of the projection L. 0 = full rank (d_out = d_in). "
             "A positive value sets d_out directly; if it exceeds d_in, a warning is "
             "printed and full rank is used. Note rank(L) <= d_out is not guaranteed "
             "to hold with equality -- see metric_learning.py's module docstring.")
    parser.add_argument("--val_by", type=str, default="loss",
        choices=["loss", "precision"],
        help="Quantity monitored for best-L selection on the held-out validation split. "
             "'loss' = the contrastive val loss. "
             "'precision' = precision@val_k (higher = better). See --val_k.")
    parser.add_argument("--val_k", type=int, default=10,
        help="k used for the validation metric when --val_by is 'precision'. 0 = R-precision "
             "on the validation split (see --precision_at_k).")
    parser.add_argument("--save_L", action=argparse.BooleanOptionalAction, default=True,
        help="Save learned L matrices to disk after training.")
    parser.add_argument("--save_L_dir", type=str, default="saved_metrics",
        help="Directory to write L matrices when --save_L is set.")
    parser.add_argument("--save_run_data", action=argparse.BooleanOptionalAction, default=True,
        help="Save per-update training diagnostics and validation stats to disk.")
    parser.add_argument("--save_run_data_dir", type=str, default="run_data",
        help="Directory to write run-data npz files when --save_run_data is set.")
    parser.add_argument("--summary_csv", type=str, default=None,
        help="Path to write the summary table as a CSV with full-precision values.")
    _all_models = list(MODEL_REGISTRY.keys())
    parser.add_argument("--models", type=str, nargs="+", default=_all_models,
        choices=_all_models, metavar="MODEL",
        help=f"Which model(s) to run. Any subset of: {_all_models}. "
             "Default: all.")
    args = parser.parse_args()
    validate_hyperparams(
        lr=args.lr, epsilon=args.epsilon, reg_lambda=args.reg_lambda,
        within_floor=args.within_floor, batch_size=args.batch_size,
        n_passes=args.n_passes,
        n_classes=args.n_classes, d_out=args.d_out, max_iter=args.max_iter,
        eval_frac=args.eval_frac, val_repeats=args.val_repeats,
        val_k=args.val_k, precision_at_k=args.precision_at_k,
        n_seeds=args.n_seeds, val_by=args.val_by,
    )

    N_CLASSES   = args.n_classes
    DATASET     = args.dataset
    MODELS      = [m for m in _all_models if m in set(args.models)]
    SAVE_L_DIR  = args.save_L_dir if args.save_L else None
    if SAVE_L_DIR is not None:
        os.makedirs(SAVE_L_DIR, exist_ok=True)
    SAVE_RUN_DATA_DIR = args.save_run_data_dir if args.save_run_data else None
    if SAVE_RUN_DATA_DIR is not None:
        os.makedirs(SAVE_RUN_DATA_DIR, exist_ok=True)

    def _load_test(train_path, eval_frac):
        test_path = train_path.replace("/train", "/test")
        if not os.path.exists(test_path):
            if eval_frac <= 0:
                raise SystemExit(
                    f"No test file at {test_path} and --eval_frac=0: there is no data left "
                    f"for final evaluation. Pass a dataset with a test split, or set "
                    f"--eval_frac > 0 so the validation split can be used instead (it will be "
                    f"reported/saved as final_eval_split='validation', not 'test').")
            print(f"  [No test file at {test_path}; final evaluation will fall back to the "
                  f"validation split and be reported/saved as final_eval_split='validation']")
            return None, None
        t_pooled, t_labels, _ = load_subset_pooled(
            test_path, n_per_class=None, n_classes=N_CLASSES
        )
        return t_pooled, t_labels

    _defaults = dict(
        eval_frac  = args.eval_frac,
        n_passes    = args.n_passes,
        batch_size = args.batch_size,
        lr         = args.lr,
        epsilon    = args.epsilon,
        reg_lambda = args.reg_lambda,
        within_floor = args.within_floor,
        val_repeats  = args.val_repeats,
        max_iter          = args.max_iter,
        n_seeds    = args.n_seeds,
        d_out      = args.d_out,
        precision_at_k = args.precision_at_k,
        val_by       = args.val_by,
        val_k        = args.val_k,
        save_L       = args.save_L,
        save_run_data= args.save_run_data,
    )
    _seed_mode = (f"split={'per_seed' if args.split_seed is None else f'fixed:{args.split_seed}'},"
                 f"diag={'per_seed' if args.diag_seed is None else f'fixed:{args.diag_seed}'},"
                 f"batch={'per_seed' if args.batch_seed is None else f'fixed:{args.batch_seed}'}")

    results = {}

    for name in MODELS:
        dir_name, d_in = MODEL_REGISTRY[name]
        path = f"embeddings/{DATASET}/{dir_name}/train.npz"
        cfg = dict(_defaults)
        validate_hyperparams(context=name, **cfg)
        print(f"\nLoading {name}...")


        pooled, labels, _ = load_subset_pooled(path, n_per_class=None, n_classes=N_CLASSES)
        test_pooled, test_labels = _load_test(path, cfg["eval_frac"])
        result = run_experiment_multi_seed(
            name, pooled, labels,
            d_in=d_in, n_classes=N_CLASSES,
            n_seeds=cfg["n_seeds"], save_L_dir=SAVE_L_DIR if cfg["save_L"] else None,
            eval_frac=cfg["eval_frac"],
            n_passes=cfg["n_passes"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"], epsilon=cfg["epsilon"],
            reg_lambda=cfg["reg_lambda"], within_floor=cfg["within_floor"], val_repeats=cfg["val_repeats"],
            max_iter=cfg["max_iter"],
            d_out=cfg["d_out"],
            precision_at_k=cfg["precision_at_k"],
            val_by=cfg["val_by"], val_k=cfg["val_k"],
            split_seed=args.split_seed, diag_seed=args.diag_seed, batch_seed=args.batch_seed,
            test_pooled=test_pooled, test_labels=test_labels,
            save_run_data=cfg["save_run_data"], save_run_data_dir=SAVE_RUN_DATA_DIR,
        )
        results[name] = result
        del pooled, labels, test_pooled, test_labels
        gc.collect()

    # k=0 is already resolved to R against the final-eval pool. deltas are paired per
    # seed (baseline on that seed's own split); interval is a 95% t-interval over
    # seed-level deltas, NOT a population CI (no document-sampling/test-set uncertainty)

    def _append_delta_col(row, row_dict, label, stats):
        if stats is None:
            return row + f"  {'':>8s}"
        dm, dsd, lo, hi = stats
        row_dict[f"delta_{label}_mean"] = dm
        row_dict[f"delta_{label}_std"] = dsd
        row_dict[f"delta_{label}_ci_lo"] = lo
        row_dict[f"delta_{label}_ci_hi"] = hi
        sign = "+" if dm >= 0 else ""
        return row + f"  {sign}{dm:>7.1%}"

    _summary_rows = []
    all_ks = sorted({pk for result in results.values() for pk in result["precision_at_k"]})
    for pk in all_ks:
        mlabel = f"precision@{pk}"
        print(f"\n{'=' * 140}")
        print(f"  SUMMARY  [{mlabel}]  (paired per-seed deltas; baselines matched to each "
              f"seed's own train/final-eval split -- see run_experiment_multi_seed)")
        print(f"{'=' * 140}")
        header = (f"  {'model':22s}  {'eval_split':>10s}  {'full':>16s}  {'PCA':>16s}  "
                  f"{'learned':>16s}  {'delta_pca':>8s}  {'delta_full':>8s}")
        sep    = (f"  {'-' * 22}  {'-' * 10}  {'-' * 16}  {'-' * 16}  "
                  f"{'-' * 16}  {'-' * 8}  {'-' * 8}")
        print(header)
        print(sep)
        for name, result in results.items():
            if pk not in result["precision_at_k"]:
                continue
            base = result["baseline"][pk]
            arr = result["after"][pk]
            n_seeds_here = len(arr)
            full_arr, pca_arr = base["full"], base["pca"]
            a_mean = arr.mean()
            a_std = arr.std(ddof=1) if n_seeds_here > 1 else float("nan")
            f_mean = full_arr.mean()
            f_std = full_arr.std(ddof=1) if n_seeds_here > 1 else float("nan")
            p_mean = pca_arr.mean()
            p_std = pca_arr.std(ddof=1) if n_seeds_here > 1 else float("nan")
            eval_split = ",".join(sorted(set(result["final_eval_splits"])))
            dstats = result["delta_stats"][pk]
            sign_p = "+" if dstats["pca"][0] >= 0 else ""
            sign_f = "+" if dstats["full"][0] >= 0 else ""
            row = (f"  {name:22s}  {eval_split:>10s}  "
                  f"{f_mean:>7.1%} ± {f_std:>5.1%}  "
                  f"{p_mean:>7.1%} ± {p_std:>5.1%}  "
                  f"{a_mean:>7.1%} ± {a_std:>5.1%}  "
                  f"{sign_p}{dstats['pca'][0]:>7.1%}  "
                  f"{sign_f}{dstats['full'][0]:>7.1%}")
            row_dict = dict(
                model=name, k=pk, eval_split=eval_split, n_seeds=n_seeds_here,
                seed_mode=_seed_mode,
                split_seed_mode=result.get("split_seed_mode", ""),
                interval_type=result.get("interval_type", ""),
                interval_excludes=result.get("interval_excludes", ""),
                learned_mean=a_mean, learned_std=a_std,
                full_eval_mean=f_mean, full_eval_std=f_std,
                pca_eval_mean=p_mean, pca_eval_std=p_std,
            )
            row = _append_delta_col(row, row_dict, "full", dstats["full"])
            row = _append_delta_col(row, row_dict, "pca", dstats["pca"])
            print(row)
            _summary_rows.append(row_dict)

    if args.summary_csv is not None and _summary_rows:
        import csv
        _csv_dir = os.path.dirname(args.summary_csv)
        if _csv_dir:
            os.makedirs(_csv_dir, exist_ok=True)
        with open(args.summary_csv, "w", newline="") as _csv_f:
            _writer = csv.DictWriter(_csv_f, fieldnames=list(_summary_rows[0].keys()))
            _writer.writeheader()
            _writer.writerows(_summary_rows)
        print(f"\n  Summary saved to {args.summary_csv}")

    total_elapsed = time.time() - t_start
    max_mem_mb = get_max_memory_mb()
    print(f"\n{'=' * 60}")
    print(f"  RESOURCE USAGE")
    print(f"{'=' * 60}")
    print(f"  Total time elapsed : {format_duration(total_elapsed)} "
          f"({total_elapsed:.1f}s)")
    print(f"  Peak RSS (CPU)     : {max_mem_mb:.1f} MB")
