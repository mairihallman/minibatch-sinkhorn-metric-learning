"""Training diagnostics, saved as {diag_dir}/{model}_seed{seed}.npz.

  sv              (T_sv, min(d_out, d_in))  singular values of L

Saved only when ot=True:
  ot_eps          (T_ot, N_pairs, 3)        OT_eps = <C, P> + eps KL(P || a b^T)
  kl              (T_ot, N_pairs, 3)        KL(P || a b^T), uniform a, b
  eps_eff         (T_ot, N_pairs)           resolved absolute epsilon per pair
  pair_names      (N_pairs,)                axis-1 labels
  coupling_names  (3,)                      ["cross", "self_x", "self_y"]

Schedules (set independently by sv_at and ot_at, which give T_sv and T_ot rows):
  - "step": logs before every attempted update, including skipped ones (L unchanged), so
    rows line up 1:1 with run_data's train_updates and train_applied. For ot_at="step",
    N_pairs = 4 on each attempt's sampled batches in train_grads order: between (a, b),
    between (a', b'), within (a, a'), within (b, b').
  - "checkpoint": logs on validation_loss_contrastive calls. With val_by="precision" or
    ewma_selection.patch, those occur at update 0, after the first attempt, and every
    log_every applied updates (1:1 with eval_updates). Otherwise val_by="loss" also logs
    on each validation-loss call. For ot_at="checkpoint", N_pairs = 2P + K (P=K(K-1)/2),
    using the same training batches every time (validation batches on those extra
    calls): the P between-class pairs (i < j) for draw 0, the P between-class pairs for
    draw 1, then the K within-class pairs.

Axis 2 of ot_eps and kl is the coupling: cross (x, y), self (x, x), self (y, y). The
three couplings of a pair share one epsilon, resolved on the cross cost as in
metric_learning._sinkhorn_div_single. OT and KL come from separate plain
sinkhorn.Sinkhorn solves at the same epsilon, threshold, and max_iter. Because
_sinkhorn_div_single uses OTT's symmetric momentum solver for self-couplings, converged
solves match up to solver tolerance, while unconverged self-couplings can differ.
"""

import os
import re

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from functools import partial
from ott.geometry import costs, pointcloud
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn

_PAIR_NAMES = ["between_ab", "between_a2b2", "within_aa2", "within_bb2"]
_COUPLING_NAMES = ["cross", "self_x", "self_y"]


def install(module, diag_dir, ot, sv_at="step", ot_at="step"):
    """Wrap train_grads, run_experiment, and (for checkpoint schedules)
    validation_loss_contrastive on module (metric_learning).

    Call after mean_objective.patch or mmd_objective.patch, if used. With
    ewma_selection.py, pass a callback via ewma_selection.patch(..., install_diag=...)
    instead so selection calls are not logged. When ot is False, only singular values
    are saved and ot_at is ignored. See the module docstring for schedules."""
    os.makedirs(diag_dir, exist_ok=True)
    resolve_eps = module._resolve_eps

    def solve(x, y, eps, max_iter, threshold):
        n, m = x.shape[0], y.shape[0]
        a, b = jnp.ones(n) / n, jnp.ones(m) / m
        geom = pointcloud.PointCloud(x, y, epsilon=eps, cost_fn=costs.SqEuclidean())
        out = sinkhorn.Sinkhorn(max_iterations=max_iter, threshold=threshold,
                                inner_iterations=1)(linear_problem.LinearProblem(geom, a=a, b=b))
        P = out.matrix
        kl = jnp.sum(jsp.special.xlogy(P, P * n * m)) - jnp.sum(P) + 1.0   # generalized KL, ab^T sums to 1
        return out.reg_ot_cost, kl

    def one_pair(x, y, epsilon, max_iter, threshold):
        eps = resolve_eps(x, y, epsilon)
        r = [solve(x, y, eps, max_iter, threshold),
             solve(x, x, eps, max_iter, threshold),
             solve(y, y, eps, max_iter, threshold)]
        return jnp.stack([o for o, _ in r]), jnp.stack([k for _, k in r]), eps

    @partial(jax.jit, static_argnames=["max_iter"])
    def ot_step_diag(L, x_a, x_a_prime, x_b, x_b_prime, epsilon, max_iter, threshold):
        za, zap, zb, zbp = x_a @ L.T, x_a_prime @ L.T, x_b @ L.T, x_b_prime @ L.T
        xs = jnp.stack([za, zap, za, zb])
        ys = jnp.stack([zb, zbp, zap, zbp])
        return jax.vmap(lambda x, y: one_pair(x, y, epsilon, max_iter, threshold))(xs, ys)

    @partial(jax.jit, static_argnames=["max_iter"])
    def ot_bank_diag(L, bank, epsilon, max_iter, threshold):
        proj = bank[0] @ L.T                                # (K, 2, batch, d_out)
        K = proj.shape[0]
        pi = jnp.array([i for i in range(K) for j in range(i + 1, K)])
        pj = jnp.array([j for i in range(K) for j in range(i + 1, K)])
        xs = jnp.concatenate([proj[pi, 0], proj[pi, 1], proj[:, 0]])
        ys = jnp.concatenate([proj[pj, 0], proj[pj, 1], proj[:, 1]])
        return jax.vmap(lambda x, y: one_pair(x, y, epsilon, max_iter, threshold))(xs, ys)

    svd = jax.jit(lambda L: jnp.linalg.svd(L, compute_uv=False))

    buf = {"sv": [], "ot_eps": [], "kl": [], "eps_eff": []}

    inner_train_grads = module.train_grads

    def train_grads_logged(L, L_init, x_a, x_a_prime, x_b, x_b_prime, reg_lambda,
                           epsilon=0.05, max_iter=300, threshold=module._SINKHORN_THRESHOLD,
                           within_floor=1e-6):
        if sv_at == "step":
            buf["sv"].append(np.asarray(svd(L)))
        if ot and ot_at == "step":
            o, k, e = ot_step_diag(L, x_a, x_a_prime, x_b, x_b_prime, epsilon, max_iter, threshold)
            buf["ot_eps"].append(np.asarray(o))
            buf["kl"].append(np.asarray(k))
            buf["eps_eff"].append(np.asarray(e))
        return inner_train_grads(L, L_init, x_a, x_a_prime, x_b, x_b_prime, reg_lambda,
                                 epsilon, max_iter, threshold, within_floor=within_floor)

    bank_pair_names = []

    if sv_at == "checkpoint" or (ot and ot_at == "checkpoint"):
        inner_val_loss = module.validation_loss_contrastive

        def val_loss_logged(L, L_init, class_batches, reg_lambda, epsilon=0.05, max_iter=300,
                            threshold=module._SINKHORN_THRESHOLD, within_floor=1e-6):
            if sv_at == "checkpoint":
                buf["sv"].append(np.asarray(svd(L)))
            if ot and ot_at == "checkpoint":
                o, k, e = ot_bank_diag(L, class_batches, epsilon, max_iter, threshold)
                buf["ot_eps"].append(np.asarray(o))
                buf["kl"].append(np.asarray(k))
                buf["eps_eff"].append(np.asarray(e))
                if not bank_pair_names:
                    K = class_batches.shape[1]
                    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
                    bank_pair_names.extend(
                        [f"between_{i}_{j}_draw{d}" for d in (0, 1) for i, j in pairs]
                        + [f"within_{c}" for c in range(K)])
            return inner_val_loss(L, L_init, class_batches, reg_lambda, epsilon, max_iter,
                                  threshold, within_floor=within_floor)

        module.validation_loss_contrastive = val_loss_logged

    inner_run_experiment = module.run_experiment

    def run_experiment_logged(name, *args, **kwargs):
        for v in buf.values():
            v.clear()
        result = inner_run_experiment(name, *args, **kwargs)
        # run_experiment_multi_seed names each run "{model} (seed={seed})"
        mt = re.match(r"^(.*) \(seed=(\d+)\)$", name)
        model, seed = (mt.group(1), int(mt.group(2))) if mt else (name, kwargs.get("seed", 0))
        data = {k: np.stack(v) for k, v in buf.items() if v}
        if ot:
            data["pair_names"] = np.array(bank_pair_names if ot_at == "checkpoint" else _PAIR_NAMES)
            data["coupling_names"] = np.array(_COUPLING_NAMES)
        path = os.path.join(diag_dir, f"{model}_seed{seed}.npz")
        np.savez(path, **data)
        print(f"  Saved training diagnostics to {path}")
        return result

    module.train_grads = train_grads_logged
    module.run_experiment = run_experiment_logged
