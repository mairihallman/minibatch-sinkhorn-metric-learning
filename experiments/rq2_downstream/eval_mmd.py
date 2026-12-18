"""Downstream evaluation of the Gaussian kernel vs OT (Sinkhorn) and the linear kernel.

Same metrics, default max k and paired bootstrap as eval_mean_vs_ot.py. Pairs
{model}_seed*.npy by seed index across --metrics_dir (Gaussian kernel),
--sinkhorn_metrics_dir (OT) and --centroid_metrics_dir (linear kernel). Seed indices and
matrix shapes must match. Each bootstrap replicate uses the same seed and query draws
for all three objectives.

In the outputs under --out_dir, learned is the Gaussian kernel, sinkhorn is OT and
centroid is the linear kernel:
  - {model}_{knn,precision,precision_within_split,map,map_within_split}_curve.csv:
    k,sinkhorn_mean,sinkhorn_std,centroid_mean,centroid_std,learned_mean,learned_std
  - {model}_bootstrap_ci.csv (--bootstrap only): quantity in {learned, delta_sinkhorn,
    delta_centroid}. delta_sinkhorn = Gaussian kernel - OT and delta_centroid = Gaussian
    kernel - linear kernel
  - summary_metrics.csv (one file for all models; --summary_csv changes the path):
    model,metric,k,sinkhorn_mean,sinkhorn_std,centroid_mean,centroid_std,learned_mean,
    learned_std

Example:
  python experiments/rq2_downstream/eval_mmd.py \\
    --dataset ag_news --n_classes 4 --models word2vec \\
    --metrics_dir outputs/rq1_rq2/mmd/ag_news/d_out64/saved_metrics \\
    --sinkhorn_metrics_dir outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics \\
    --centroid_metrics_dir outputs/rq1_rq2/mean/ag_news/d_out64/saved_metrics \\
    --out_dir outputs/rq2_downstream/ag_news/d_out64/gaussian --bootstrap
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import copy
import csv
import itertools
import math
import re
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import eval_learned_metric as elm  # noqa: E402
from metric_learning import (  # noqa: E402
    load_subset_pooled,
    knn_correct_per_query,
    retrieval_per_query,
    format_duration,
    get_max_memory_mb,
)

COMPARATORS = ("sinkhorn", "centroid")
ARMS = ("learned",) + COMPARATORS      # learned = the mmd arm


def _seed_map(metrics_dir, model):
    out = {}
    for p in elm._find_seed_paths(metrics_dir, model):
        m = re.search(r"_seed(\d+)\.npy$", os.path.basename(p))
        out[int(m.group(1))] = p
    return out


def _load_Ls(paths, shape):
    Ls = []
    for p in paths:
        L = np.load(p)
        if L.shape != shape:
            raise SystemExit(f"shape mismatch for {p}: expected {shape}, got {L.shape}")
        Ls.append(jnp.asarray(L, dtype=jnp.float32))
    return Ls


def _write_curve_csv(path, ks, curves):
    # curves[arm] = (mean, std)
    header = ["k"] + [f"{c}_{s}" for c in COMPARATORS for s in ("mean", "std")] \
        + ["learned_mean", "learned_std"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, k in enumerate(ks):
            writer.writerow([k] + [curves[c][j][i] for c in COMPARATORS for j in (0, 1)]
                            + [curves["learned"][0][i], curves["learned"][1][i]])


def _stack(Ls, fn, n_eval, K):
    # filled one seed at a time so only one (N, K) temp is alive next to the stack
    out = np.empty((len(Ls), n_eval, K), dtype=np.float32)
    for s, L in enumerate(Ls):
        out[s] = fn(L)
    return out


# all arms reuse the learned arm's seed_idx/query_idx (or weights)

def _bootstrap_replicates_paired(arrays, class_indices, n_bootstrap, rng):
    S = arrays["learned"].shape[0]
    reps = {a: np.empty(n_bootstrap, dtype=np.float64) for a in arrays}
    for b in range(n_bootstrap):
        seed_idx = rng.integers(0, S, size=S)
        query_idx = elm._stratified_resample(class_indices, rng)
        for a, arr in arrays.items():
            reps[a][b] = arr[seed_idx][:, query_idx].mean(axis=1).mean()
    return reps


def _contingency_reps_paired(args, class_indices, preds, stat_for_pred, rng):
    S = preds["learned"].shape[0]
    n_bootstrap = args.n_bootstrap
    mults = elm._stratified_contingency_multiplicities(class_indices, n_bootstrap, rng)
    seed_idx_all = rng.integers(0, S, size=(n_bootstrap, S))  # shared by all arms

    def _arm(arm_preds):
        stat_per_seed = np.empty((S, n_bootstrap), dtype=np.float64)
        for s in range(S):
            conf_s = elm._contingency_batch(arm_preds[s], class_indices, mults, args.n_classes)
            stat_per_seed[s] = stat_for_pred(arm_preds[s])(conf_s)
        return stat_per_seed[seed_idx_all, np.arange(n_bootstrap)[:, None]].mean(axis=1)

    return {a: _arm(p) for a, p in preds.items()}


def _row(model, args, metric_name, k, quantity, point, lo, hi, n_seeds):
    return dict(
        model=model, metric=metric_name, k=k, quantity=quantity,
        point_estimate=point, ci_lower=float(lo), ci_upper=float(hi),
        n_seeds=n_seeds, n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed, ci_level=args.ci,
        c_simul="", simul_ci_lower="", simul_ci_upper="",
    )


def _emit_scalar(rows, model, args, metric_name, n_seeds, points, reps):
    lo, hi = elm._percentile_ci(reps["learned"], args.ci)
    rows.append(_row(model, args, metric_name, "", "learned", points["learned"], lo, hi, n_seeds))
    print(f"  [bootstrap {metric_name}] learned:     {points['learned']:.4f}  "
          f"CI[{args.ci:.0%}]=({lo:.4f}, {hi:.4f})")
    for c in COMPARATORS:
        delta_point = points["learned"] - points[c]
        lo, hi = elm._percentile_ci(reps["learned"] - reps[c], args.ci)
        rows.append(_row(model, args, metric_name, "", f"delta_{c}", delta_point, lo, hi, n_seeds))
        print(f"  [bootstrap {metric_name}] delta_{c:<9s}: {delta_point:+.4f}  "
              f"CI[{args.ci:.0%}]=({lo:+.4f}, {hi:+.4f})")


def _valid_ks(args, metric_name, max_k):
    requested = list(range(1, max_k + 1)) if args.bootstrap_k is None else args.bootstrap_k
    valid = []
    for k in requested:
        if k > max_k:
            print(f"  [Warning] --bootstrap_k {k} exceeds {metric_name}'s max_k={max_k}; skipping.")
        else:
            valid.append(k)
    return valid


def _new_simuls(n_bootstrap):
    return {c: dict(accum=np.zeros(n_bootstrap), se=[], point=[], rows=[]) for c in COMPARATORS}


def _emit_curve_block(rows, simuls, model, args, metric_name, ks, reps, points, n_seeds):
    # reps[arm]: (B, len(ks)); points[arm]: (len(ks),)
    verbose = args.bootstrap_k is not None
    learned_los, learned_his = elm._percentile_ci_block(reps["learned"], args.ci)
    delta = {}
    for c in COMPARATORS:
        delta_block = reps["learned"] - reps[c]
        delta_points = points["learned"] - points[c]
        delta_los, delta_his = elm._percentile_ci_block(delta_block, args.ci)
        ses = elm._colwise_std(delta_block)
        # near-zero-spread columns divide by inf -> ratio 0, so they never own the max
        safe_ses = np.where(ses >= elm._SIMUL_SE_FLOOR, ses, np.inf)
        ratios = np.abs(delta_block - delta_points[None, :]) / safe_ses[None, :]
        np.maximum(simuls[c]["accum"], ratios.max(axis=1), out=simuls[c]["accum"])
        simuls[c]["se"].extend(ses.tolist())  # actual se, not the floor
        simuls[c]["point"].extend(delta_points.tolist())
        delta[c] = (delta_points, delta_los, delta_his)

    for j, k in enumerate(ks):
        learned_point = float(points["learned"][j])
        rows.append(_row(model, args, metric_name, k, "learned", learned_point,
                         learned_los[j], learned_his[j], n_seeds))
        if verbose:
            print(f"  [bootstrap {metric_name} k={k}] learned:     "
                  f"{learned_point:.4f}  CI[{args.ci:.0%}]="
                  f"({learned_los[j]:.4f}, {learned_his[j]:.4f})")
        for c in COMPARATORS:
            delta_points, delta_los, delta_his = delta[c]
            point_est = float(delta_points[j])
            row = _row(model, args, metric_name, k, f"delta_{c}", point_est,
                       delta_los[j], delta_his[j], n_seeds)
            rows.append(row)
            simuls[c]["rows"].append(row)
            if verbose:
                print(f"  [bootstrap {metric_name} k={k}] delta_{c:<9s}: "
                      f"{point_est:+.4f}  CI[{args.ci:.0%}]="
                      f"({delta_los[j]:+.4f}, {delta_his[j]:+.4f})")


def _finish_simuls(simuls, args):
    for simul in simuls.values():
        # accumulator holds |deviations|, so the args.ci quantile is already two-sided
        c = float(np.quantile(simul["accum"], args.ci))
        for row, se, point_est in zip(simul["rows"], simul["se"], simul["point"]):
            row["c_simul"] = c
            row["simul_ci_lower"] = point_est - c * se
            row["simul_ci_upper"] = point_est + c * se


def _bootstrap_dense_paired(model, args, rng, rows, class_indices, backend_info,
                            metric_name, stacks):
    n_seeds = stacks["learned"].shape[0]
    valid_ks = _valid_ks(args, metric_name, stacks["learned"].shape[-1])
    if not valid_ks:
        return

    t0 = time.time()
    seed_weights, query_weights = elm._bootstrap_curve_weights(
        n_seeds, class_indices, args.n_bootstrap, rng)
    dt_weights = time.time() - t0

    simuls = _new_simuls(args.n_bootstrap)
    backend = backend_info["backend"]
    block_k = backend_info["block_k"]
    verbose = args.bootstrap_k is not None
    timers = {"transfer": 0.0, "compile": 0.0, "compute": 0.0}
    query_weights_dev = seed_weights_dev = block_b = None
    if backend == "gpu":
        block_b = backend_info["block_b"] or elm._auto_block_b(
            args.n_bootstrap, query_weights.shape[1], n_seeds, block_k)
        t0 = time.time()
        query_weights_dev = jax.device_put(query_weights)
        seed_weights_dev = jax.device_put(seed_weights)
        timers["transfer"] += time.time() - t0

    t_metric = time.time()
    for start in range(0, len(valid_ks), block_k):
        block_ks = valid_ks[start:start + block_k]
        k_indices = np.asarray(block_ks, dtype=int) - 1
        # every arm sees the same weights; each is just another seed stack
        reps = {}
        for arm, stack in stacks.items():
            if backend == "gpu":
                reps[arm], _ = elm._bootstrap_curve_block_gpu(
                    stack, [], seed_weights_dev, query_weights_dev,
                    k_indices, block_k, block_b, timers)
            else:
                reps[arm], _ = elm._bootstrap_curve_block(
                    stack, [], seed_weights, query_weights, k_indices)
        points = {arm: stack[:, :, k_indices].mean(axis=(0, 1)) for arm, stack in stacks.items()}
        _emit_curve_block(rows, simuls, model, args, metric_name, block_ks, reps, points, n_seeds)

    _finish_simuls(simuls, args)
    dt_metric = time.time() - t_metric
    if not verbose:
        extra = (f" | transfer {timers['transfer']:.1f}s  compile {timers['compile']:.1f}s  "
                 f"compute {timers['compute']:.1f}s" if backend == "gpu" else "")
        print(f"  [bootstrap {metric_name}] {len(valid_ks)} k x {args.n_bootstrap} reps "
              f"x ({n_seeds} seeds x {len(stacks)} arms) | weights {dt_weights:.1f}s{extra} | "
              f"total {dt_weights + dt_metric:.1f}s")


def _bootstrap_streamed_paired(model, args, rng, rows, class_indices, backend_info,
                               metric_name, metric, max_k, train_emb, train_lab,
                               eval_emb, eval_lab, Ls, curve_means):
    n_seeds = len(Ls["learned"])
    valid_ks = _valid_ks(args, metric_name, max_k)
    if not valid_ks:
        return
    k_indices = np.asarray(valid_ks, dtype=int) - 1

    t0 = time.time()
    seed_weights, query_weights = elm._bootstrap_curve_weights(
        n_seeds, class_indices, args.n_bootstrap, rng)
    dt_weights = time.time() - t0

    t0 = time.time()
    full = {}
    for arm in ARMS:
        full[arm], _ = elm._streamed_bootstrap_reps(
            train_emb, train_lab, eval_emb, eval_lab, Ls[arm], [], max_k, metric,
            args.eval_query_chunk, seed_weights, query_weights, valid_ks, backend_info)
    dt_metric = time.time() - t0

    # ci/std/sup-t are all columnwise, so slicing k into blocks gives the same
    # numbers as one big block, just without the extra (B, K) temporaries
    simuls = _new_simuls(args.n_bootstrap)
    block_k = backend_info["block_k"]
    for kb0 in range(0, len(valid_ks), block_k):
        sl = slice(kb0, min(kb0 + block_k, len(valid_ks)))
        _emit_curve_block(
            rows, simuls, model, args, metric_name, valid_ks[sl],
            {a: full[a][:, sl] for a in ARMS},
            {a: curve_means[a][k_indices][sl] for a in ARMS}, n_seeds)
    _finish_simuls(simuls, args)

    if args.bootstrap_k is None:
        print(f"  [bootstrap {metric_name}] {len(valid_ks)} k x {args.n_bootstrap} reps "
              f"x ({n_seeds} seeds x {len(ARMS)} arms) [streamed] | weights {dt_weights:.1f}s | "
              f"total {dt_weights + dt_metric:.1f}s")


def _cluster_probe(Ls, train_emb, train_lab, eval_emb, eval_lab, args, tag):
    clust, cpred, probe, ppred = [], [], [], []
    for s, L in enumerate(Ls):
        c, p = elm._clustering_metrics(eval_emb, eval_lab, L, n_clusters=args.n_classes)
        clust.append(c)
        cpred.append(p)
        acc, f1, pr = elm._logreg_probe(train_emb, train_lab, eval_emb, eval_lab, L, args.n_classes, max_iter=args.probe_max_iter)
        probe.append((acc, f1))
        ppred.append(pr)
        print(f"  [{tag} seed {s}] cluster/probe done")
    return clust, np.stack(cpred, axis=0), probe, np.stack(ppred, axis=0)


def _process_model(model, args, summary_rows, backend_info=None):
    dir_name, _ = elm.MODEL_REGISTRY[model]
    base = f"embeddings/{args.dataset}/{dir_name}"
    train_path = f"{base}/train.npz"
    eval_path = f"{base}/{args.split}.npz"

    dirs = {"learned": args.metrics_dir, "sinkhorn": args.sinkhorn_metrics_dir,
            "centroid": args.centroid_metrics_dir}
    paths = {arm: _seed_map(d, model) for arm, d in dirs.items()}
    if not paths["learned"]:
        print(f"\n[Warning] No {model}_seed*.npy found under {args.metrics_dir}; skipping.")
        return
    for arm in COMPARATORS:
        if set(paths["learned"]) != set(paths[arm]):
            raise SystemExit(f"{model}: seed sets differ, mmd={sorted(paths['learned'])} "
                             f"{arm}={sorted(paths[arm])}")
    seeds = sorted(paths["learned"])

    print(f"\n{'=' * 72}\n  MODEL  {model}  ({len(seeds)} seeds, mmd vs sinkhorn vs centroid)\n{'=' * 72}")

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
    train_cls_min = elm._min_class_count(train_lab, args.n_classes)
    # within-split is self-excluded, so a query has per-class-size - 1 same-class neighbours
    eval_cls_min = elm._min_class_count(eval_lab, args.n_classes) - 1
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

    shape = np.load(paths["learned"][seeds[0]]).shape
    print(f"  L shape: {shape}")
    Ls = {arm: _load_Ls([paths[arm][s] for s in seeds], shape) for arm in ARMS}
    n_seeds = len(seeds)

    # chunking queries would break retrieval_per_query's identity-based
    # self-exclusion when eval_emb is train_emb
    can_stream = eval_emb is not train_emb
    n_eval = eval_emb.shape[0]
    eval_lab_arr = np.asarray(eval_lab)

    clust, cpred, probe, ppred = {}, {}, {}, {}
    for arm in ARMS:
        clust[arm], cpred[arm], probe[arm], ppred[arm] = _cluster_probe(
            Ls[arm], train_emb, train_lab, eval_emb, eval_lab, args, arm)

    rng = np.random.default_rng(args.bootstrap_seed)
    class_indices = elm._stratified_indices(eval_lab_arr)
    rows = []
    t_bootstrap_start = time.time()

    # order matters: the shared rng gives each metric its draw in this exact order
    specs = [
        ("knn", args.knn_max_k, None,
         lambda L: knn_correct_per_query(train_emb, train_lab, eval_emb, eval_lab, L,
                                         args.knn_max_k, n_classes=args.n_classes)),
        ("precision", args.precision_max_k, "precision",
         lambda L: retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L,
                                       args.precision_max_k, "precision")),
        ("precision_within_split", args.precision_max_k_within_split, None,
         lambda L: retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L,
                                       args.precision_max_k_within_split, "precision")),
        ("map", args.map_max_k, "map",
         lambda L: retrieval_per_query(train_emb, train_lab, eval_emb, eval_lab, L,
                                       args.map_max_k, "map")),
        ("map_within_split", args.map_max_k_within_split, None,
         lambda L: retrieval_per_query(eval_emb, eval_lab, eval_emb, eval_lab, L,
                                       args.map_max_k_within_split, "map")),
    ]
    curves = {}
    for name, K, streamed_metric, fn in specs:
        streamed = can_stream and streamed_metric is not None
        stacks = None
        seed_curves = {}
        if streamed:
            for arm in ARMS:
                seed_curves[arm], _ = elm._streamed_curve_sums(
                    train_emb, train_lab, eval_emb, eval_lab, Ls[arm], [], K,
                    streamed_metric, args.eval_query_chunk)
        else:
            stacks = {arm: _stack(Ls[arm], fn, n_eval, K) for arm in ARMS}
            seed_curves = {arm: stack.mean(axis=1) for arm, stack in stacks.items()}
        curves[name] = {arm: (sc.mean(axis=0), sc.std(axis=0)) for arm, sc in seed_curves.items()}
        _write_curve_csv(os.path.join(args.out_dir, f"{model}_{name}_curve.csv"),
                         list(range(1, K + 1)), curves[name])
        print(f"  {name}@{K}: " + " | ".join(f"{arm} {curves[name][arm][0][-1]:.3%}" for arm in ARMS))

        if args.bootstrap:
            if streamed:
                _bootstrap_streamed_paired(
                    model, args, rng, rows, class_indices, backend_info, name,
                    streamed_metric, K, train_emb, train_lab, eval_emb, eval_lab,
                    Ls, {arm: curves[name][arm][0] for arm in ARMS})
            else:
                _bootstrap_dense_paired(
                    model, args, rng, rows, class_indices, backend_info, name, stacks)
        del stacks, seed_curves

    def _summ(metric, k, vals):
        row = dict(model=model, metric=metric, k=k)
        for c in COMPARATORS:
            row[f"{c}_mean"], row[f"{c}_std"] = vals[c]
        row["learned_mean"], row["learned_std"] = vals["learned"]
        summary_rows.append(row)

    def _fmt(vals):
        return " | ".join(f"{arm} {vals[arm][0]:.3%}" for arm in ARMS)

    for k in args.map_at_k:
        if k <= args.map_max_k:
            vals = {arm: (curves["map"][arm][0][k - 1], curves["map"][arm][1][k - 1]) for arm in ARMS}
            _summ("map", k, vals)
            print(f"  MAP@{k}: {_fmt(vals)}")
        else:
            print(f"  [Warning] --map_at_k {k} exceeds --map_max_k={args.map_max_k}; "
                  f"skipping in summary.")
        if k <= args.map_max_k_within_split:
            vals = {arm: (curves["map_within_split"][arm][0][k - 1],
                          curves["map_within_split"][arm][1][k - 1]) for arm in ARMS}
            _summ("map_within_split", k, vals)
            print(f"  MAP@{k} (within-split): {_fmt(vals)}")
        else:
            print(f"  [Warning] --map_at_k {k} exceeds --map_max_k_within_split="
                  f"{args.map_max_k_within_split}; skipping within-split row in summary.")

    for metric_name in ("cluster_acc", "nmi", "ari"):
        vals = {}
        for arm in ARMS:
            v = np.array([c[metric_name] for c in clust[arm]])
            vals[arm] = (v.mean(), v.std())
        _summ(metric_name, args.n_classes, vals)
        print(f"  {metric_name}: {_fmt(vals)}")
    for i, metric_name in enumerate(("probe_acc", "probe_macro_f1")):
        vals = {}
        for arm in ARMS:
            v = np.array([p[i] for p in probe[arm]])
            vals[arm] = (v.mean(), v.std())
        _summ(metric_name, "", vals)
        print(f"  {metric_name}: {_fmt(vals)}")

    if args.bootstrap:
        # probe_acc: per-query correctness, plain per-query bootstrap
        correct = {arm: (ppred[arm] == eval_lab_arr).astype(np.float64) for arm in ARMS}
        reps = _bootstrap_replicates_paired(correct, class_indices, args.n_bootstrap, rng)
        _emit_scalar(rows, model, args, "probe_acc", n_seeds,
                     {arm: float(correct[arm].mean()) for arm in ARMS}, reps)

        n_clusters = args.n_classes
        # exact Hungarian via all permutations when K! is small, else freeze the
        # full-data match per pred array
        if math.factorial(n_clusters) <= 40320:
            _perms = np.array(list(itertools.permutations(range(n_clusters))))

            def _cluster_acc_stat_for_pred(pred):
                return lambda conf: elm._cluster_acc_from_contingency(conf, _perms)
        else:
            def _cluster_acc_stat_for_pred(pred):
                _, perm = elm._cluster_acc_stat(pred, eval_lab_arr, n_clusters, return_perm=True)
                return lambda conf: elm._cluster_acc_from_contingency(conf, perm[None, :])

        # same draw order as eval_learned_metric with --nmi_bootstrap shared
        contingency = dict(
            cluster_acc=dict(preds=cpred,
                             point=lambda pred, y: elm._cluster_acc_stat(pred, y, n_clusters),
                             stat_for_pred=_cluster_acc_stat_for_pred),
            nmi=dict(preds=cpred,
                     point=lambda pred, y: normalized_mutual_info_score(y, pred),
                     stat_for_pred=lambda pred: elm._nmi_from_contingency),
            ari=dict(preds=cpred,
                     point=lambda pred, y: adjusted_rand_score(y, pred),
                     stat_for_pred=lambda pred: elm._ari_from_contingency),
            probe_macro_f1=dict(preds=ppred,
                                point=lambda pred, y: f1_score(y, pred, average="macro",
                                                               zero_division=0),
                                stat_for_pred=lambda pred: elm._macro_f1_from_contingency),
        )
        for metric_name, d in contingency.items():
            points = {arm: float(np.mean([d["point"](d["preds"][arm][s], eval_lab_arr)
                                          for s in range(n_seeds)])) for arm in ARMS}
            reps = _contingency_reps_paired(
                args, class_indices, d["preds"], d["stat_for_pred"], rng)
            _emit_scalar(rows, model, args, metric_name, n_seeds, points, reps)

        out_path = os.path.join(args.out_dir, f"{model}_bootstrap_ci.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Wrote {out_path}")
        print(f"  [bootstrap] total: {format_duration(time.time() - t_bootstrap_start)}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _all_models = list(elm.MODEL_REGISTRY.keys())
    parser.add_argument("--models", nargs="+", default=_all_models,
        choices=_all_models, metavar="MODEL")
    parser.add_argument("--metrics_dir", required=True,
        help="{model}_seed*.npy from the MMD runs (the 'learned' arm).")
    parser.add_argument("--sinkhorn_metrics_dir", required=True,
        help="{model}_seed*.npy from the Sinkhorn runs. Seeds must match.")
    parser.add_argument("--centroid_metrics_dir", required=True,
        help="{model}_seed*.npy from the batch-centroid runs. Seeds must match.")
    parser.add_argument("--dataset", default="ag_news")
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--probe_max_iter", type=int, default=100000,
        help="Maximum number of L-BFGS iterations for the logistic regression probe.")
    parser.add_argument("--knn_max_k", type=int, default=1000)
    # None = resolved per model from the label counts, see _process_model
    parser.add_argument("--precision_max_k", type=int, default=None)
    parser.add_argument("--precision_max_k_within_split", type=int, default=None)
    parser.add_argument("--map_max_k", type=int, default=None)
    parser.add_argument("--map_max_k_within_split", type=int, default=None)
    parser.add_argument("--map_at_k", type=int, nargs="+",
        default=[1, 5, 10, 50, 100, 1000, 1899])
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--summary_csv", type=str, default=None)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--n_bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap_seed", type=int, default=2026)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--bootstrap_k", type=int, nargs="+", default=None)
    parser.add_argument("--bootstrap_backend", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--bootstrap_block_k", type=int, default=512)
    parser.add_argument("--bootstrap_block_b", type=int, default=0)
    parser.add_argument("--eval_query_chunk", type=int, default=4096)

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

    backend_info = elm._resolve_bootstrap_backend(args) if args.bootstrap else None

    summary_rows = []
    for model in args.models:
        _process_model(model, args, summary_rows, backend_info)
        if summary_rows:
            with open(summary_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)

    print(f"\n  Time: {format_duration(time.time() - t_start)}  |  Peak RSS: {get_max_memory_mb():.1f} MB")


if __name__ == "__main__":
    main()
