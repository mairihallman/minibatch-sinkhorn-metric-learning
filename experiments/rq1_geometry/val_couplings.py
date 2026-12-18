"""
Coupling diagnostics on validation batches, using the selected metrics.

For each run:
  1. Redo the training/validation split.
  2. Recompute Sinkhorn diagnostics on the same training batches used
     during training, then check that they match the logged values.
  3. Shuffle each class's validation docs and cut them into R draws. Each draw has two
     batches of batch_size docs per class.
  4. Run the Sinkhorn solves for every comparison in each draw, with the same solver
     settings as the training loss.
  5. Save the results to outputs/rq1_geometry/val_couplings/{group}/.

Comparison names (same as ot_diagnostics.py):
  between_{i}_{j}_draw0  first batches of classes i and j (i < j)
  between_{i}_{j}_draw1  second batches of classes i and j (i < j)
  within_{c}             the two batches of class c

Groups:
  rq1_ag    AG News RQ1 runs (val_by=precision)
  rq1_db    DBpedia RQ1 runs (val_by=precision)
  sweep_ag  AG News sweep (lr=5e-3, val_by=loss)

Usage:
  python experiments/rq1_geometry/val_couplings.py --group rq1_ag --val_precision
  python experiments/rq1_geometry/val_couplings.py --group sweep_ag --xla_no_triton_gemm

Runs that already have an .npz are skipped. If a run crashes, the error is saved in a
.error file and the next run starts. Failed reproduction checks don't stop a run, so
check the printed deviations.
"""

import argparse
import csv
import os
import re
import sys
import traceback

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# match the sweep training flag before importing jax
if "--xla_no_triton_gemm" in sys.argv:
    os.environ["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

_SWEEP_ROOT_LR5E3 = os.path.join("outputs", "rq3", "sweep", "train")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402
import numpy as np  # noqa: E402
from ott.geometry import costs, pointcloud  # noqa: E402
from ott.solvers import linear  # noqa: E402
from ott.solvers.linear import acceleration  # noqa: E402
from ott.solvers.linear.implicit_differentiation import ImplicitDiff  # noqa: E402

import metric_learning as ml  # noqa: E402

_MODELS = ["word2vec", "glove", "fasttext", "mpnet", "bge"]
_MODEL_DIR = {
    "word2vec": "word2vec",
    "glove": "glove",
    "fasttext": "fasttext",
    "mpnet": "all-mpnet-base-v2",
    "bge": "bge-large-en-v1.5",
}

_THRESH = ml._SINKHORN_THRESHOLD
_MAX_ITER = 100  # all RQ1 and sweep runs used max_iter=100


def _one_pair_loss_solver(x, y, epsilon):
    """Run the three Sinkhorn solves for one comparison: cross, self_x and self_y.

    The solver settings are copied from OTT's sinkhorn_divergence, which the training
    loss uses. Also calls the loss's own function, ml._sinkhorn_div_single, to check
    that they match.

    Returns 9-tuple:
      costs_3         (3,) reg_ot_cost for [cross, self_x, self_y]
      kls_3           (3,) KL(P || a x b), uniform a, b
      converged_3     (3,) convergence flags
      n_iter_3        (3,) iteration counts
      eps_eff         scalar, resolved epsilon shared by all three solves
      transport_costs_3 (3,) transport cost <P, C> for each coupling
      loss_div        scalar, divergence from ml._sinkhorn_div_single
      loss_conv_3     (3,) convergence from ml._sinkhorn_div_single
      loss_n_iter_3   (3,) n_iters from ml._sinkhorn_div_single
    """
    n, m = x.shape[0], y.shape[0]
    a = jnp.ones(n) / n
    b = jnp.ones(m) / m
    eps = ml._resolve_eps(x, y, epsilon)

    # same geoms as prepare_divergences + share_epsilon; copy_epsilon is a no-op
    # here bc all three already use the same absolute eps_eff
    geom_xy = pointcloud.PointCloud(
        x, y, epsilon=eps, cost_fn=costs.SqEuclidean(), relative_epsilon=None
    )
    geom_xx = pointcloud.PointCloud(
        x, x, epsilon=eps, cost_fn=costs.SqEuclidean(), relative_epsilon=None
    )
    geom_yy = pointcloud.PointCloud(
        y, y, epsilon=eps, cost_fn=costs.SqEuclidean(), relative_epsilon=None
    )

    kwargs = dict(
        max_iterations=_MAX_ITER,
        threshold=_THRESH,
        inner_iterations=1,
        implicit_diff=ImplicitDiff(),
    )
    kwargs_sym = dict(kwargs)
    kwargs_sym.update(
        parallel_dual_updates=True,
        momentum=acceleration.Momentum(start=0, value=0.5),
        anderson=None,
        implicit_diff=ImplicitDiff(symmetric=True),
    )

    out_xy = linear.solve(geom_xy, a=a, b=b, **kwargs)
    out_xx = linear.solve(geom_xx, a=a, b=a, **kwargs_sym)
    out_yy = linear.solve(geom_yy, a=b, b=b, **kwargs_sym)

    costs_3 = jnp.stack([out_xy.reg_ot_cost, out_xx.reg_ot_cost, out_yy.reg_ot_cost])

    # KL(P || a x b) with uniform weights; xlogy handles P=0 entries
    P_xy = out_xy.matrix
    kl_xy = jnp.sum(jsp.special.xlogy(P_xy, P_xy * n * m)) - jnp.sum(P_xy) + 1.0
    P_xx = out_xx.matrix
    kl_xx = jnp.sum(jsp.special.xlogy(P_xx, P_xx * n * n)) - jnp.sum(P_xx) + 1.0
    P_yy = out_yy.matrix
    kl_yy = jnp.sum(jsp.special.xlogy(P_yy, P_yy * m * m)) - jnp.sum(P_yy) + 1.0
    kls_3 = jnp.stack([kl_xy, kl_xx, kl_yy])

    # bool -> float32 so vmap stacks all outputs the same way
    converged_3 = jnp.stack(
        [
            out_xy.converged.astype(jnp.float32),
            out_xx.converged.astype(jnp.float32),
            out_yy.converged.astype(jnp.float32),
        ]
    )

    # iteration count: unused errors slots are -1
    n_iter_3 = jnp.stack(
        [
            jnp.sum(out_xy.errors > -1).astype(jnp.float32),
            jnp.sum(out_xx.errors > -1).astype(jnp.float32),
            jnp.sum(out_yy.errors > -1).astype(jnp.float32),
        ]
    )

    # transport cost <P, C>; cost_matrix materializes the full (n x m) matrix
    tc_xy = jnp.sum(P_xy * geom_xy.cost_matrix)
    tc_xx = jnp.sum(P_xx * geom_xx.cost_matrix)
    tc_yy = jnp.sum(P_yy * geom_yy.cost_matrix)
    transport_costs_3 = jnp.stack([tc_xy, tc_xx, tc_yy])

    # loss's own divergence; should match costs_3[0]-0.5*(costs_3[1]+costs_3[2])
    loss_div, loss_n_iter_3, loss_conv_3, _ = ml._sinkhorn_div_single(
        x, y, epsilon, _MAX_ITER
    )

    return (
        costs_3,
        kls_3,
        converged_3,
        n_iter_3,
        eps,
        transport_costs_3,
        loss_div.astype(jnp.float32),
        loss_conv_3,
        loss_n_iter_3,
    )


@jax.jit
def _bank_draw_diag(L, bank, epsilon):
    """Run _one_pair_loss_solver on every comparison in one draw.

    bank: (K, 2, n, d) raw embeddings
    epsilon: relative epsilon (scalar float)
    Returns the same 9 outputs, each with one row per comparison, in the order of
    _comparison_names(K).
    """
    proj = bank @ L.T  # (K, 2, n, d_out)
    K = proj.shape[0]
    pi = jnp.array([i for i in range(K) for j in range(i + 1, K)])
    pj = jnp.array([j for i in range(K) for j in range(i + 1, K)])
    # between draw 0, between draw 1, within
    xs = jnp.concatenate([proj[pi, 0], proj[pi, 1], proj[:, 0]])
    ys = jnp.concatenate([proj[pj, 0], proj[pj, 1], proj[:, 1]])
    return jax.vmap(lambda x, y: _one_pair_loss_solver(x, y, epsilon))(xs, ys)


def _comparison_names(K):
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    return (
        [f"between_{i}_{j}_draw0" for i, j in pairs]
        + [f"between_{i}_{j}_draw1" for i, j in pairs]
        + [f"within_{c}" for c in range(K)]
    )


def _rq1_runs(group, models, ranks, seeds):
    """Yield (rank, model, seed, epsilon, train_dir) for RQ1 runs."""
    dataset = "ag_news" if group == "rq1_ag" else "dbpedia_14"
    eps_table = {}
    with open(
        os.path.join(ROOT, "experiments", "rq1_rq2_shared", "hyperparameters.csv"),
        newline="",
    ) as f:
        for row in csv.DictReader(f):
            if row["objective"] == "sinkhorn" and row["dataset"] == dataset:
                eps_table.setdefault(int(row["d_out"]), {})[row["model"]] = float(
                    row["epsilon"]
                )
    base = os.path.join("outputs", "rq1_rq2", "sinkhorn", dataset)
    for rank in sorted(ranks):
        rank_dir = os.path.join(base, f"d_out{rank}")
        for model in models:
            for seed in sorted(seeds):
                yield rank, model, seed, eps_table[rank][model], rank_dir


def _sweep_root(group):
    return _SWEEP_ROOT_LR5E3


def _sweep_runs(group, models, cells, seeds):
    """Yield (cell, model, seed, epsilon, batch_size, train_dir) for sweep runs."""
    base = _sweep_root(group)
    for cell in sorted(cells):
        m = re.match(r"eps([0-9.]+)_bs(\d+)_d(\d+)$", cell)
        eps, bs = float(m.group(1)), int(m.group(2))
        train_dir = os.path.join(base, cell)
        for model in models:
            for seed in sorted(seeds):
                yield cell, model, seed, eps, bs, train_dir


def _all_sweep_cells(group):
    return sorted(os.listdir(_sweep_root(group)))


def _load_embeddings(dataset, model):
    """Load full train.npz for one (dataset, model); return (pooled, labels)."""
    ds_dir = "ag_news" if dataset in ("ag", "rq1_ag") else "dbpedia_14"
    path = os.path.join("embeddings", ds_dir, _MODEL_DIR[model], "train.npz")
    pooled, labels, _ = ml.load_subset_pooled(
        path, n_per_class=None, n_classes=4 if "ag" in dataset else 14
    )
    return np.asarray(pooled, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def _build_val_draws(pooled, labels, eval_idx, K, n, seed):
    """Cut the validation docs into R draws, each with two batches of n docs per class.

    Each class is shuffled. Draw 0 takes its first 2n docs, draw 1 takes the next 2n,
    and so on. R = floor(min_c N_c / (2n)).

    Returns:
      draws: list of R arrays, each (K, 2, n, d)  (CPU numpy, float32)
      N_c_val: (K,) ints, val doc count per class
      R: number of draws
    """
    rng = np.random.default_rng(seed + 3000)
    val_emb = pooled[eval_idx]
    val_lab = labels[eval_idx]

    per_class = []
    for c in range(K):
        idx_c = np.where(val_lab == c)[0]
        perm = rng.permutation(len(idx_c))
        per_class.append(val_emb[idx_c[perm]])

    N_c_val = np.array([len(x) for x in per_class], dtype=np.int64)
    R = int(np.floor(N_c_val.min() / (2 * n)))
    if R == 0:
        raise ValueError(
            f"Not enough val docs for even one draw: min N_c={N_c_val.min()}, n={n}"
        )

    draws = []
    for r in range(R):
        bank = np.stack(
            [
                np.stack(
                    [
                        per_class[c][r * 2 * n : r * 2 * n + n],
                        per_class[c][r * 2 * n + n : (r + 1) * 2 * n],
                    ]
                )
                for c in range(K)
            ],
            axis=0,
        )  # (K, 2, n, d)
        draws.append(bank.astype(np.float32))
    return draws, N_c_val, R


def _process_run(
    pooled,
    labels,
    train_dir,
    model,
    seed,
    epsilon,
    batch_size,
    K,
    group,
    draws_per_batch=0,
    compute_val_prec=False,
):
    """Do steps 1-4 at the top of this file for one run.

    Returns (out, summary): the arrays to save and the text to print.
    """
    train_idx, eval_idx = ml.stratified_split(np.asarray(labels), K, 0.1, seed)
    tr_emb = jnp.asarray(pooled[train_idx], dtype=jnp.float32)
    tr_lab = np.asarray(labels)[train_idx]

    L_np = np.load(os.path.join(train_dir, "saved_metrics", f"{model}_seed{seed}.npy"))
    L_j = jnp.asarray(L_np, dtype=jnp.float32)

    z = np.load(os.path.join(train_dir, "run_data", f"{model}_seed{seed}.npz"))
    d = np.load(os.path.join(train_dir, "ot_diag", f"{model}_seed{seed}.npz"))
    valid = z["val_valid"] > 0
    # RQ1: val_by=precision, so val_loss is precision (higher is better)
    # sweep: val_by=loss, so val_loss is EWMA loss (lower is better)
    is_sweep = group == "sweep_ag"
    if is_sweep:
        vi = int(np.argmin(np.where(valid, z["val_loss"], np.inf)))
    else:
        vi = int(np.argmax(np.where(valid, z["val_loss"], -np.inf)))
    sel_update = int(z["val_updates"][vi])
    ei = int(np.flatnonzero(z["eval_updates"] == sel_update)[0])

    # plain-solver values from ot_diag (for checks a and d)
    stored_cost = d["ot_eps"][ei]  # (N_cmp, 3), from plain sinkhorn
    stored_kl = d["kl"][ei]
    stored_eps = d["eps_eff"][ei]  # (N_cmp,)

    # logged by validation_loss_contrastive via _sinkhorn_div_single, i.e. same solver as here
    logged_between = float(z["eval_between"][ei])
    logged_within = float(z["eval_within"][ei])

    # train bank through the loss solver
    bank = ml.sample_all_class_batches_paired(
        tr_emb, tr_lab, batch_size, jax.random.key(seed + 1000), K
    )
    (cost_tr, kl_tr, conv_tr, nit_tr, eps_tr, tc_tr, ldiv_tr, lconv_tr, lnit_tr) = [
        np.asarray(v) for v in _bank_draw_diag(L_j, bank, epsilon)
    ]

    # check (a): cross solve vs stored ot_diag (plain solver); cross kwargs unchanged
    rc = float(
        np.max(
            np.abs(cost_tr[:, 0] - stored_cost[:, 0])
            / np.maximum(np.abs(stored_cost[:, 0]), 1e-12)
        )
    )
    rk = float(
        np.max(
            np.abs(kl_tr[:, 0] - stored_kl[:, 0])
            / np.maximum(np.abs(stored_kl[:, 0]), 1e-12)
        )
    )
    re = float(
        np.max(np.abs(eps_tr - stored_eps) / np.maximum(np.abs(stored_eps), 1e-12))
    )

    # check (b): parts div vs loss div (should match to fp precision)
    parts_div_tr = cost_tr[:, 0] - 0.5 * (cost_tr[:, 1] + cost_tr[:, 2])
    check_b_abs = float(np.max(np.abs(parts_div_tr - ldiv_tr)))
    check_b_rel = float(
        np.max(np.abs(parts_div_tr - ldiv_tr) / np.maximum(np.abs(ldiv_tr), 1e-12))
    )

    # check (c): parts averages vs logged eval_between/eval_within
    # eval_between = 0.5*(mean(draw0_divs) + mean(draw1_divs)) over between pairs
    # eval_within = mean over K classes of within-class div
    n_between = K * (K - 1) // 2
    parts_between_repro = 0.5 * (
        float(parts_div_tr[:n_between].mean())
        + float(parts_div_tr[n_between : 2 * n_between].mean())
    )
    parts_within_repro = float(parts_div_tr[2 * n_between :].mean())
    check_c_between_abs = abs(parts_between_repro - logged_between)
    check_c_between_rel = check_c_between_abs / max(abs(logged_between), 1e-12)
    check_c_within_abs = abs(parts_within_repro - logged_within)
    check_c_within_rel = check_c_within_abs / max(abs(logged_within), 1e-12)

    # check (d): informational -- self vs plain solver; expect real diffs at small eps
    check_d_selfx_cost_rel = float(
        np.max(
            np.abs(cost_tr[:, 1] - stored_cost[:, 1])
            / np.maximum(np.abs(stored_cost[:, 1]), 1e-12)
        )
    )
    check_d_selfy_cost_rel = float(
        np.max(
            np.abs(cost_tr[:, 2] - stored_cost[:, 2])
            / np.maximum(np.abs(stored_cost[:, 2]), 1e-12)
        )
    )
    check_d_selfx_kl_rel = float(
        np.max(
            np.abs(kl_tr[:, 1] - stored_kl[:, 1])
            / np.maximum(np.abs(stored_kl[:, 1]), 1e-12)
        )
    )
    check_d_selfy_kl_rel = float(
        np.max(
            np.abs(kl_tr[:, 2] - stored_kl[:, 2])
            / np.maximum(np.abs(stored_kl[:, 2]), 1e-12)
        )
    )

    # optional val precision check (RQ1 only; skip for large val sets)
    val_prec_repro = val_prec_logged = None
    if compute_val_prec:
        val_emb_j = jnp.asarray(pooled[eval_idx], dtype=jnp.float32)
        val_lab_np = np.asarray(labels)[eval_idx]
        # k=100 matches rq1 validation
        val_prec_repro = float(
            ml.mean_precision_at_k(val_emb_j, val_lab_np, L_j, k=100)[100]
        )
        # logged val precision is z["val_loss"][vi] when val_by=precision
        val_prec_logged = float(z["val_loss"][vi])

    draws, N_c_val, R = _build_val_draws(
        np.asarray(pooled, dtype=np.float32),
        np.asarray(labels),
        eval_idx,
        K,
        batch_size,
        seed,
    )

    n_cmp = len(_comparison_names(K))
    all_costs = np.zeros((R, n_cmp, 3), dtype=np.float32)
    all_kls = np.zeros((R, n_cmp, 3), dtype=np.float32)
    all_converged = np.zeros((R, n_cmp, 3), dtype=np.float32)
    all_n_iter = np.zeros((R, n_cmp, 3), dtype=np.float32)
    all_eps_eff = np.zeros((R, n_cmp), dtype=np.float32)
    all_transport_costs = np.zeros((R, n_cmp, 3), dtype=np.float32)
    all_loss_divs = np.zeros((R, n_cmp), dtype=np.float32)
    all_loss_converged = np.zeros((R, n_cmp, 3), dtype=np.float32)
    all_loss_n_iters = np.zeros((R, n_cmp, 3), dtype=np.float32)

    batch_sz = draws_per_batch if draws_per_batch > 0 else R
    for start in range(0, R, batch_sz):
        for r in range(start, min(start + batch_sz, R)):
            bank_r = jnp.asarray(draws[r], dtype=jnp.float32)
            (c_r, k_r, cv_r, ni_r, e_r, tc_r, ldiv_r, lconv_r, lnit_r) = [
                np.asarray(v) for v in _bank_draw_diag(L_j, bank_r, epsilon)
            ]
            all_costs[r] = c_r
            all_kls[r] = k_r
            all_converged[r] = cv_r
            all_n_iter[r] = ni_r
            all_eps_eff[r] = e_r
            all_transport_costs[r] = tc_r
            all_loss_divs[r] = ldiv_r
            all_loss_converged[r] = lconv_r
            all_loss_n_iters[r] = lnit_r

    cnames = np.array(_comparison_names(K))

    summary_parts = [
        f"  check(a) cross max rel dev: cost={rc:.2e} kl={rk:.2e} eps={re:.2e}",
        f"  check(b) parts vs loss div: abs={check_b_abs:.2e} rel={check_b_rel:.2e}",
        f"  check(c) vs logged eval: "
        f"between abs={check_c_between_abs:.2e} rel={check_c_between_rel:.2e}  "
        f"within abs={check_c_within_abs:.2e} rel={check_c_within_rel:.2e}",
        f"  check(d) self vs plain: selfx_cost={check_d_selfx_cost_rel:.2e} "
        f"selfy_cost={check_d_selfy_cost_rel:.2e} "
        f"selfx_kl={check_d_selfx_kl_rel:.2e} selfy_kl={check_d_selfy_kl_rel:.2e}",
        f"  val draws: R={R}, N_c_val min={N_c_val.min()}, batch_size={batch_size}",
    ]
    if val_prec_repro is not None:
        summary_parts.append(
            f"  val prec@100: repro={val_prec_repro:.6f} logged={val_prec_logged:.6f} "
            f"diff={val_prec_repro - val_prec_logged:+.2e}"
        )

    # per-kind means for the printed summary; train side uses the loss solver
    is_between = np.array([n.startswith("between") for n in cnames.tolist()])
    for kind, mask in [("between", is_between), ("within", ~is_between)]:
        mean_cost = all_costs[:, mask, 0].mean()
        mean_div = (
            all_costs[:, mask, 0]
            - 0.5 * (all_costs[:, mask, 1] + all_costs[:, mask, 2])
        ).mean()
        tr_names_arr = np.array([str(x) for x in d["pair_names"]])
        kind_mask_tr = np.array([n.startswith(kind) for n in tr_names_arr])
        tr_cost_kind = cost_tr[kind_mask_tr, 0].mean()
        tr_div_kind = (
            cost_tr[kind_mask_tr, 0]
            - 0.5 * (cost_tr[kind_mask_tr, 1] + cost_tr[kind_mask_tr, 2])
        ).mean()
        summary_parts.append(
            f"  {kind} mean cross: val={mean_cost:.5f} train={tr_cost_kind:.5f} | "
            f"div: val={mean_div:.5f} train={tr_div_kind:.5f}"
        )
    self_conv_tr = float(np.minimum(conv_tr[:, 1], conv_tr[:, 2]).mean())
    cross_conv_tr = float(conv_tr[:, 0].mean())
    summary_parts.append(
        f"  train conv (new solver): cross={cross_conv_tr:.3f} self={self_conv_tr:.3f}"
    )

    out = dict(
        # val draws, loss solver
        costs=all_costs,
        kls=all_kls,
        converged=all_converged,
        n_iter=all_n_iter,
        eps_eff=all_eps_eff,
        transport_costs=all_transport_costs,
        loss_divs=all_loss_divs,
        loss_converged=all_loss_converged,
        loss_n_iters=all_loss_n_iters,
        comparison_names=cnames,
        n_draws=np.array(R),
        N_c_val=N_c_val.astype(np.int64),
        batch_size=np.array(batch_size),
        epsilon=np.array(epsilon, dtype=np.float32),
        # train bank at selected checkpoint, loss solver
        train_cost_at_selected=cost_tr,
        train_kl_at_selected=kl_tr,
        train_eps_at_selected=eps_tr,
        train_transport_cost_at_selected=tc_tr,
        train_loss_div_at_selected=ldiv_tr,
        train_loss_conv_at_selected=lconv_tr,
        train_pair_names=d["pair_names"],
        # train bank, plain-solver values as stored in ot_diag
        train_stored_cost_ot_diag=stored_cost,
        train_stored_kl_ot_diag=stored_kl,
        train_stored_eps_ot_diag=stored_eps,
        repro_max_rel_dev_cost=np.array(rc),  # check (a) cross cost
        repro_max_rel_dev_kl=np.array(rk),  # check (a) cross kl
        repro_max_rel_dev_eps=np.array(re),  # check (a) eps
        check_b_parts_vs_loss_max_abs=np.array(check_b_abs),
        check_b_parts_vs_loss_max_rel=np.array(check_b_rel),
        check_c_between_abs=np.array(check_c_between_abs),
        check_c_between_rel=np.array(check_c_between_rel),
        check_c_within_abs=np.array(check_c_within_abs),
        check_c_within_rel=np.array(check_c_within_rel),
        check_d_selfx_cost_rel=np.array(check_d_selfx_cost_rel),
        check_d_selfy_cost_rel=np.array(check_d_selfy_cost_rel),
        check_d_selfx_kl_rel=np.array(check_d_selfx_kl_rel),
        check_d_selfy_kl_rel=np.array(check_d_selfy_kl_rel),
        solver=np.bytes_(b"loss_solver"),
        xla_flags=np.bytes_(os.environ.get("XLA_FLAGS", "")),
    )
    if val_prec_repro is not None:
        out["val_prec_repro"] = np.array(val_prec_repro)
        out["val_prec_logged"] = np.array(val_prec_logged)

    return out, "\n".join(summary_parts)


def _resolve_output_dir(group):
    return os.path.join("outputs", "rq1_geometry", "val_couplings", group)


def run_rq1(group, models, ranks, seeds, draws_per_batch, compute_val_prec):
    dataset = "ag" if group == "rq1_ag" else "db"
    K = 4 if group == "rq1_ag" else 14
    batch_size = 128  # all RQ1 runs used batch_size=128

    emb_cache = {}

    for rank, model, seed, epsilon, train_dir in _rq1_runs(group, models, ranks, seeds):
        print(f"\n--- {group} d_out{rank} {model} seed{seed} eps={epsilon} ---")

        out_dir = os.path.join(_resolve_output_dir(group), f"d_out{rank}")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{model}_seed{seed}.npz")
        err_path = os.path.join(out_dir, f"{model}_seed{seed}.error")

        if os.path.exists(path):
            print(f"  [skip] already exists: {path}")
            continue

        try:
            key = (dataset, model)
            if key not in emb_cache:
                emb_cache[key] = _load_embeddings(dataset, model)
            pooled, labels = emb_cache[key]

            out, summary = _process_run(
                pooled,
                labels,
                train_dir,
                model,
                seed,
                epsilon,
                batch_size,
                K,
                group,
                draws_per_batch,
                compute_val_prec,
            )
            print(summary)
            np.savez(path, **out)
            print(f"  Saved to {path}")
            if os.path.exists(err_path):
                os.remove(err_path)
        except Exception as exc:
            msg = f"{group} d_out{rank} {model} seed{seed}: {type(exc).__name__}: {exc}"
            print(f"  [error] {msg}")
            with open(err_path, "w") as f:
                f.write(msg + "\n\n" + traceback.format_exc())


def run_sweep(group, models, cells, seeds, draws_per_batch):
    K = 4  # AG News
    dataset = "ag"

    emb_cache = {}

    for cell, model, seed, epsilon, batch_size, train_dir in _sweep_runs(
        group, models, cells, seeds
    ):
        print(
            f"\n--- {group} {cell} {model} seed{seed} eps={epsilon} bs={batch_size} ---"
        )

        out_dir = os.path.join(_resolve_output_dir(group), cell)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{model}_seed{seed}.npz")
        err_path = os.path.join(out_dir, f"{model}_seed{seed}.error")

        if os.path.exists(path):
            print(f"  [skip] already exists: {path}")
            continue

        try:
            key = (dataset, model)
            if key not in emb_cache:
                emb_cache[key] = _load_embeddings(dataset, model)
            pooled, labels = emb_cache[key]

            out, summary = _process_run(
                pooled,
                labels,
                train_dir,
                model,
                seed,
                epsilon,
                batch_size,
                K,
                group,
                draws_per_batch,
                compute_val_prec=False,
            )
            print(summary)
            np.savez(path, **out)
            print(f"  Saved to {path}")
            if os.path.exists(err_path):
                os.remove(err_path)
        except Exception as exc:
            msg = f"{group} {cell} {model} seed{seed}: {type(exc).__name__}: {exc}"
            print(f"  [error] {msg}")
            with open(err_path, "w") as f:
                f.write(msg + "\n\n" + traceback.format_exc())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--group", required=True, choices=["rq1_ag", "rq1_db", "sweep_ag"]
    )
    parser.add_argument(
        "--models", nargs="+", default=_MODELS, help="Model names (default: all five)."
    )
    parser.add_argument(
        "--ranks",
        nargs="+",
        type=int,
        default=[0, 64, 128],
        help="Ranks to process for rq1_* groups.",
    )
    parser.add_argument(
        "--cells",
        nargs="+",
        default=None,
        help="Cell directory names to process for sweep_ag (default: all).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(range(5)),
        help="Seeds to process (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--draws_per_batch",
        type=int,
        default=0,
        help="Process draws in chunks of this size (0 = all at once).",
    )
    parser.add_argument(
        "--val_precision",
        action="store_true",
        help="Recompute val precision@100 for RQ1 runs (slow on large val sets).",
    )
    parser.add_argument(
        "--xla_no_triton_gemm",
        action="store_true",
        help="Set XLA_FLAGS=--xla_gpu_enable_triton_gemm=false before JAX init. "
        "Must also be in sys.argv before import (see top of file). "
        "Use for groups trained with that flag (sweep); omit for RQ1.",
    )
    args = parser.parse_args()

    if args.group in ("rq1_ag", "rq1_db"):
        run_rq1(
            args.group,
            args.models,
            args.ranks,
            args.seeds,
            args.draws_per_batch,
            args.val_precision,
        )
    else:
        cells = args.cells if args.cells is not None else _all_sweep_cells(args.group)
        run_sweep(args.group, args.models, cells, args.seeds, args.draws_per_batch)


if __name__ == "__main__":
    main()
