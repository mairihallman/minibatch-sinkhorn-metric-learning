"""Mahalanobis ground-metric learning with mini-batch Sinkhorn divergences.

Each update samples an ordered pair of distinct classes (a, b) and two disjoint
mini-batches per class, then minimizes the contrastive log-ratio loss

    loss = -log(between) + log(within) + reg,    reg = reg_lambda * ||L - L_init||_F^2

where between and within average the between- and within-class Sinkhorn divergences (see
train_grads). The Mahalanobis ground cost is c(u, v) = ||L(u - v)||^2 = ||Lu - Lv||^2,
so embeddings are projected via Z = X @ L.T and passed to OTT-JAX as squared-Euclidean
point clouds.

Scale and boundedness:
  - With relative epsilon (eps = epsilon * mean_cost), rescaling L -> cL (c > 0) scales
    every Sinkhorn divergence by c^2 whenever _EPSILON_FLOOR is inactive. The
    unregularized log ratio is therefore invariant to isotropic scaling whenever
    _EPSILON_FLOOR, _DIVERGENCE_FLOOR, and within_floor are inactive, so reg_lambda = 0
    does not identify the scale of L.
  - _resolve_eps reads PointCloud.mean_cost_matrix directly instead of OTT's
    stopped-gradient relative_epsilon, so gradients flow through eps back to L.
  - reg = reg_lambda * ||L - L_init||_F^2 fixes the scale of L when reg_lambda > 0 by
    pulling L toward L_init.
  - Because c(u, v) <= D ||L||_F^2 (where D = max ||u - v||^2 over the batch), between
    <= D ||L||_F^2 and -log(between) decreases at most logarithmically in ||L||_F, while
    reg grows quadratically. For reg_lambda > 0, the loss is coercive and bounded below
    for any within_floor >= 0. For reg_lambda = 0, clamping within at its floor leaves
    -log(between) + const, which is unbounded below as ||L||_F grows.
  - The log floors (_DIVERGENCE_FLOOR and within_floor) only keep logarithms finite. A
    non-positive or non-finite between or within divergence still invalidates the update
    or validation checkpoint (see run_experiment).

What is learned: distances, divergences, and retrieval depend on L only through the
metric M = L^T L. For any orthogonal Q, (QL)^T (QL) = L^T L, so L is identified only up
to left-orthogonal transforms. The penalty ||L - L_init||_F^2 is not invariant to Q; it
anchors L's orientation to L_init. Compare M, its eigenvalues, or induced distances
across runs rather than raw entries or ||L||. The output dimension d_out is only an
upper bound on rank: rank(L) <= d_out is not guaranteed to hold with equality.

Debiased Sinkhorn divergences resolve eps once on (x, y) via _resolve_eps and pass it to
ott.tools.sinkhorn_divergence with share_epsilon=True so (x, x) and (y, y) reuse the
same eps, as required for non-negativity and OT-MMD interpolation (Feydy et al.).
_EPSILON_FLOOR prevents eps = 0 and NaN outputs when all points in both batches collapse
to one point. Gradients use ImplicitDiff for O(1) memory in max_iter instead of
O(max_iter) for unrolled backpropagation.
"""

import os
# disable JAX's 75% GPU prealloc so torch and JAX can share the device
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax
# persistent XLA compile cache, safe to delete. JAX_COMPILATION_CACHE_DIR overrides the path.
# 2s minimum so only the expensive sinkhorn/implicit-diff graphs get cached
jax.config.update("jax_compilation_cache_dir",
                  os.environ.get("JAX_COMPILATION_CACHE_DIR", ".jax_cache"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)
import jax.numpy as jnp
import torch
from ott.geometry import pointcloud
from ott.geometry import costs
from ott.solvers.linear.implicit_differentiation import ImplicitDiff
from ott.tools.sinkhorn_divergence import sinkhorn_divergence as ott_sinkhorn_divergence
from functools import partial
import time
import resource
import optax

_TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MAX_DIST_ELEMS = 2 ** 28    # cap on query_batch * n_train per distance tile (~1GB float32)

_SINKHORN_THRESHOLD = 1e-5
_SINKHORN_MIN_CONVERGED_FRAC = 0.3    # <30% of the 12 solves converged (flat mean, same as
                                       # validation_loss_contrastive) = failure. steps only apply
                                       # at >=2x this (60%); [30%,60%) is a skip, not a failure
_SINKHORN_FAIL_LIMIT = 100            # consecutive failed steps before aborting, [30%,60%) skips don't count
_VAL_INVALID_LIMIT = 100              # consecutive invalid validation checks before aborting
_MAX_ATTEMPT_FACTOR = 2               # attempt cap = this * n_updates. hitting it just ends the
                                       # run early, no abort; _SINKHORN_FAIL_LIMIT is the actual
                                       # pathology guard
_EPSILON_FLOOR = 1e-12       # zero mean cost (L=0, coincident batches) resolves eps=0 and OTT-JAX
                              # 0.6.0 returns NaN (checked on CPU). only breaks exact
                              # scale-equivariance in that collapsed regime, where div is ~0 anyway
_DIVERGENCE_FLOOR = 1e-6     # floor inside both logs of the loss. purely numerical, keeps the logs
                              # finite on an already-valid step. NOT a validity check: nonpositive
                              # or non-finite between/within invalidates the step/checkpoint
                              # before this is ever applied


class SinkhornNotSinkhorning(RuntimeError):
    """Raised when training or validation aborts in run_experiment (see its docstring).
    tune.py catches this to prune Optuna trials, and ewma_selection.py catches it to
    save aborted seeds and continue."""

def load_subset_pooled(path, n_per_class=500, n_classes=2, seed=0):
    """Load pooled embeddings from an .npz file with keys `pooled` and `labels`.

    Subsamples n_per_class rows per class without replacement (or loads all rows when
    n_per_class is None). Output rows are grouped by class: all of class 0, then class
    1, and so on. Returns (pooled, labels, idx) as float32/int32 JAX arrays and a NumPy
    index array into the file. Raises ValueError if a class has too few examples."""
    data = np.load(path)
    pooled_all = data["pooled"]
    labels_all = data["labels"]

    rng = np.random.default_rng(seed)
    idx_list = []
    for c in range(n_classes):
        class_idx = np.where(labels_all == c)[0]
        if n_per_class is None:
            idx_list.append(class_idx)
        else:
            if len(class_idx) < n_per_class:
                raise ValueError(
                    f"Class {c} has only {len(class_idx)} examples, "
                    f"requested {n_per_class}."
                )
            sample = rng.choice(class_idx, size=n_per_class, replace=False)
            idx_list.append(sample)
    idx = np.concatenate(idx_list)

    pooled = pooled_all[idx].astype(np.float32)
    labels_out = labels_all[idx].astype(np.int32)
    d = pooled.shape[1]
    mean_pooled_norm = np.linalg.norm(pooled, axis=1).mean()

    print(f"  Loaded {len(pooled)} sentences across {n_classes} classes, "
          f"d={d}, mean_pooled_norm={mean_pooled_norm:.2f}")

    return jnp.array(pooled), jnp.array(labels_out, dtype=jnp.int32), idx


def _resolve_eps(x, y, epsilon):
    """Resolve relative epsilon against the (x, y) mean squared Euclidean cost, floored
    at _EPSILON_FLOOR. Reads mean_cost_matrix directly so gradients flow through eps
    (see the module docstring)."""
    # PointCloud(relative_epsilon="mean").epsilon is stop_gradient'd inside OTT
    # (Geometry.epsilon_scheduler), which freezes eps wrt L -> wrong grad.
    # mean_cost_matrix has no stop_gradient. forward value is bit-identical, only grad differs
    mean_cost = pointcloud.PointCloud(x, y, cost_fn=costs.SqEuclidean()).mean_cost_matrix
    return jnp.maximum(epsilon * mean_cost, _EPSILON_FLOOR)


def _sinkhorn_div_single(x, y, epsilon, max_iter, threshold=_SINKHORN_THRESHOLD):
    """Debiased Sinkhorn divergence for one pair of point clouds (un-jitted for vmap).

    Resolves one shared epsilon via _resolve_eps (see the module docstring). Returns
    (div, iters, conv, eps_eff), where iters and conv are length-3 float32 arrays in
    solve order: cross (x, y), self (x, x), self (y, y)."""
    eps_eff = _resolve_eps(x, y, epsilon)
    div, out = ott_sinkhorn_divergence(
        pointcloud.PointCloud, x, y,
        cost_fn=costs.SqEuclidean(),
        epsilon=eps_eff,
        relative_epsilon=None,
        share_epsilon=True,
        solve_kwargs=dict(
            max_iterations=max_iter,
            threshold=threshold,
            inner_iterations=1,
            implicit_diff=ImplicitDiff(),
        ),
    )
    iters = jnp.array(out.n_iters, dtype=jnp.float32)      # (3,)
    conv = jnp.array(out.converged, dtype=jnp.float32)     # (3,)
    return div, iters, conv, eps_eff


@partial(jax.jit, static_argnames=["max_iter"])
def sinkhorn_divergence_batch(xs, ys, epsilon=0.05, max_iter=300, threshold=_SINKHORN_THRESHOLD):
    """Batched debiased Sinkhorn divergence via vmap over _sinkhorn_div_single.

    xs has shape (P, n, d) and ys has shape (P, m, d). Returns (divs, iters, converged,
    eps_eff) with shapes (P,), (P, 3), (P, 3), and (P,). Columns of iters and converged
    are in solve order: cross (x, y), self (x, x), self (y, y)."""
    fn = partial(_sinkhorn_div_single, epsilon=epsilon, max_iter=max_iter, threshold=threshold)
    divs, iters, converged, eps_eff = jax.vmap(fn)(xs, ys)
    return divs, iters, converged, eps_eff


def make_optimizer(
    lr, steps
):
    schedule = optax.schedules.exponential_decay(
        init_value=lr,
        transition_steps=steps,
        decay_rate=0.01,
        transition_begin=0,
        staircase=False,
        )
    
    return optax.adam(schedule,b1=0.9,b2=0.9)

@partial(jax.jit, static_argnames=["max_iter"])
def train_grads(L, L_init,
                x_a, x_a_prime, x_b, x_b_prime,
                reg_lambda, epsilon=0.05, max_iter=300,
                threshold=_SINKHORN_THRESHOLD, within_floor=1e-6):
    """Contrastive loss and gradient on one class pair (a, b); does not update L.

    With Z_a = x_a @ L.T (and likewise for a', b, b'):

        between = 0.5 * (S_eps(Z_a, Z_b) + S_eps(Z_a', Z_b'))
        within  = 0.5 * (S_eps(Z_a, Z_a') + S_eps(Z_b, Z_b'))
        reg     = reg_lambda * ||L - L_init||_F^2
        loss    = -log(max(between, _DIVERGENCE_FLOOR))
                  + log(max(within, max(within_floor, _DIVERGENCE_FLOOR))) + reg

    Returns an 11-tuple: (loss, grads, between, within, reg, between_cross_conv,
    between_self_conv, within_cross_conv, within_self_conv, mean_iters, mean_converged).
    The four *_conv values give the converged fraction in each solve bucket, and
    mean_iters and mean_converged average over all 12 Sinkhorn solves."""
    def loss_fn(L):
        za       = x_a       @ L.T
        za_prime = x_a_prime @ L.T
        zb       = x_b       @ L.T
        zb_prime = x_b_prime @ L.T

        btw_xs = jnp.stack([za, za_prime])       # (2, n, d)
        btw_ys = jnp.stack([zb, zb_prime])
        win_xs = jnp.stack([za, zb])             # (2, n, d)
        win_ys = jnp.stack([za_prime, zb_prime])
        bdivs, biters, bconv, _ = sinkhorn_divergence_batch(
            btw_xs, btw_ys, epsilon=epsilon, max_iter=max_iter, threshold=threshold)
        wdivs, witers, wconv, _ = sinkhorn_divergence_batch(
            win_xs, win_ys, epsilon=epsilon, max_iter=max_iter, threshold=threshold)

        between = 0.5 * (bdivs[0] + bdivs[1])
        within  = 0.5 * (wdivs[0] + wdivs[1])
        reg = reg_lambda * jnp.sum((L - L_init) ** 2)

        between_safe = jnp.maximum(between, _DIVERGENCE_FLOOR)
        within_safe = jnp.maximum(within, jnp.maximum(within_floor, _DIVERGENCE_FLOOR))
        loss = -jnp.log(between_safe) + jnp.log(within_safe) + reg

        # bconv/wconv: (2, 3), columns = [cross (x,y), self (x,x), self (y,y)]
        between_cross_conv = jnp.mean(bconv[:, 0])
        between_self_conv  = jnp.mean(bconv[:, 1:])
        within_cross_conv  = jnp.mean(wconv[:, 0])
        within_self_conv   = jnp.mean(wconv[:, 1:])
        mean_iters = jnp.mean(jnp.concatenate([biters.reshape(-1), witers.reshape(-1)]))
        mean_converged = jnp.mean(jnp.concatenate([bconv.reshape(-1), wconv.reshape(-1)]))
        return loss, (between, within, reg, between_cross_conv, between_self_conv,
                      within_cross_conv, within_self_conv, mean_iters, mean_converged)

    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(L)
    return (loss, grads) + aux


@partial(jax.jit, static_argnames=["optimizer"])
def apply_grads(L, opt_state, optimizer, grads):
    """Apply one unchecked optimizer step and return (L_new, opt_state_new). Prefer
    apply_grads_checked so non-finite gradients or states are rejected."""
    updates, opt_state_new = optimizer.update(grads, opt_state, L)
    L_new = optax.apply_updates(L, updates)
    return L_new, opt_state_new


@partial(jax.jit, static_argnames=["optimizer"])
def apply_grads_checked(L, opt_state, optimizer, grads):
    """Run apply_grads and commit only if grads, candidate L, and candidate opt_state
    are all finite.

    Returns (ok, L_new, opt_state_new, reason) as JAX arrays. When ok is False, L_new
    and opt_state_new keep the values of L and opt_state. reason is an int scalar: 0 for
    non-finite gradients, 1 for a non-finite candidate L or opt_state, and 2 for ok."""
    grads_finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)]))
    L_cand, opt_state_cand = apply_grads(L, opt_state, optimizer, grads)
    cand_finite = jnp.all(jnp.array(
        [jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves((L_cand, opt_state_cand))]))
    ok = jnp.logical_and(grads_finite, cand_finite)
    L_new = jnp.where(ok, L_cand, L)
    opt_state_new = jax.tree.map(
        lambda new, old: jnp.where(ok, new, old), opt_state_cand, opt_state)
    reason = jnp.where(jnp.logical_not(grads_finite), 0, jnp.where(jnp.logical_not(cand_finite), 1, 2))
    return ok, L_new, opt_state_new, reason


@partial(jax.jit, static_argnames=["max_iter"])
def validation_loss_contrastive(L, L_init, class_batches, reg_lambda, epsilon=0.05, max_iter=300,
                                threshold=_SINKHORN_THRESHOLD, within_floor=1e-6):
    """Evaluate the contrastive loss over repeats and all unordered class pairs.

    class_batches has shape (R, K, 2, batch_size, d), where R is the number of repeats
    (R = 1 for the fixed training batches). Each repeat computes each class's
    within-class divergence once and reuses it across pairs, matching the expectation of
    train_grads under uniform pair draws. reg is computed once and added to the mean.

    Returns (loss, mean_between, mean_within, reg, mean_iters, mean_converged,
    all_converged, all_valid). all_converged is True iff every Sinkhorn solve converged.
    all_valid is True iff loss and reg are finite and every pair's averaged
    between-class divergence and every class's within-class divergence are finite and
    strictly positive."""
    R, K = class_batches.shape[0], class_batches.shape[1]
    projected = class_batches @ L.T  # (R, K, 2, batch, d_out)
    reg = reg_lambda * jnp.sum((L - L_init) ** 2)

    pair_i = jnp.array([i for i in range(K) for j in range(i + 1, K)])
    pair_j = jnp.array([j for i in range(K) for j in range(i + 1, K)])

    def one_repeat(proj_r):
        xa, xap = proj_r[pair_i, 0], proj_r[pair_i, 1]
        xb, xbp = proj_r[pair_j, 0], proj_r[pair_j, 1]
        b1, b1i, b1c, _ = sinkhorn_divergence_batch(xa, xb, epsilon=epsilon, max_iter=max_iter, threshold=threshold)
        b2, b2i, b2c, _ = sinkhorn_divergence_batch(xap, xbp, epsilon=epsilon, max_iter=max_iter, threshold=threshold)
        wc, wci, wcc, _ = sinkhorn_divergence_batch(
            proj_r[:, 0], proj_r[:, 1], epsilon=epsilon, max_iter=max_iter, threshold=threshold)

        between_pair = 0.5 * (b1 + b2)                     # (P,)
        within_pair = 0.5 * (wc[pair_i] + wc[pair_j])      # (P,)
        between_safe = jnp.maximum(between_pair, _DIVERGENCE_FLOOR)
        within_safe = jnp.maximum(within_pair, jnp.maximum(within_floor, _DIVERGENCE_FLOOR))
        ell = -jnp.log(between_safe) + jnp.log(within_safe)

        all_iters = jnp.concatenate([b1i.reshape(-1), b2i.reshape(-1), wci.reshape(-1)])
        all_conv  = jnp.concatenate([b1c.reshape(-1), b2c.reshape(-1), wcc.reshape(-1)])
        all_div   = jnp.concatenate([between_pair, within_pair, wc])
        all_div_valid = jnp.all(jnp.isfinite(all_div)) & jnp.all(all_div > 0.0)
        return (jnp.mean(ell), jnp.mean(between_pair), jnp.mean(within_pair),
               jnp.mean(all_iters), jnp.mean(all_conv), jnp.all(all_conv),
               all_div_valid)

    (losses, betweens, withins, iters, conv_frac, conv_all,
     div_valid_all) = jax.vmap(one_repeat)(projected)

    loss = jnp.mean(losses) + reg
    mean_between   = jnp.mean(betweens)
    mean_within    = jnp.mean(withins)
    mean_iters     = jnp.mean(iters)
    mean_converged = jnp.mean(conv_frac)
    all_converged  = jnp.all(conv_all)
    all_valid      = jnp.logical_and(jnp.all(div_valid_all),
                                     jnp.logical_and(jnp.isfinite(loss), jnp.isfinite(reg)))

    return loss, mean_between, mean_within, reg, mean_iters, mean_converged, all_converged, all_valid


def embedding_diagnostics(name, pooled, labels, n_classes):
    X = np.array(pooled)
    norms = np.linalg.norm(X, axis=1)
    print(f"  [{name}] norm  mean={norms.mean():.3f}  std={norms.std():.3f}  "
          f"min={norms.min():.3f}  max={norms.max():.3f}")
    labels_np = np.array(labels)
    for c in range(n_classes):
        c_norms = norms[labels_np == c]
        print(f"    class {c}: norm mean={c_norms.mean():.3f}  std={c_norms.std():.3f}")


def init_L(d_out, d_in):
    """Full-rank identity initialization."""
    if d_out != d_in:
        raise ValueError("Reduced-rank initialization must use pca_projection().")
    return jnp.eye(d_out, d_in, dtype=jnp.float32)


def sample_all_class_batches_paired(pooled, labels, batch_size, rng_key, n_classes):
    """Draw two disjoint mini-batches of size batch_size for each of the n_classes
    classes. Returns shape (n_classes, 2, batch_size, d). Raises ValueError if any class
    has fewer than 2 * batch_size examples."""
    keys = jax.random.split(rng_key, n_classes)
    batches = []
    for c in range(n_classes):
        class_all = pooled[labels == c]
        n_avail = class_all.shape[0]
        if n_avail < 2 * batch_size:
            raise ValueError(
                f"Class {c} has {n_avail} examples; need >= {2 * batch_size} "
                f"for two disjoint eval batches of size {batch_size}."
            )
        idx = jax.random.choice(keys[c], n_avail, (2 * batch_size,),
                                replace=False)
        batches.append(jnp.stack([class_all[idx[:batch_size]],
                                  class_all[idx[batch_size:]]]))
    return jnp.stack(batches)  # (K, 2, batch_size, d)


def sample_validation_bank(pooled, labels, batch_size, rng_key, n_classes, n_repeats):
    """Stack n_repeats independent calls to sample_all_class_batches_paired.

    Returns shape (n_repeats, n_classes, 2, batch_size, d) for
    validation_loss_contrastive. The two batches within each repeat and class are
    disjoint, but repeats may overlap. Raises ValueError if n_repeats < 1."""
    if n_repeats < 1:
        raise ValueError(f"sample_validation_bank: n_repeats must be >= 1, got {n_repeats}")
    keys = jax.random.split(rng_key, n_repeats)
    return jnp.stack([
        sample_all_class_batches_paired(pooled, labels, batch_size, keys[r], n_classes)
        for r in range(n_repeats)
    ])  # (R, K, 2, batch_size, d)


def sample_class_pair_with_within(pooled, labels, batch_size, rng_key,
                                  n_classes, pair_weights=None, pools=None):
    """Sample one ordered pair of distinct classes (a, b) and two disjoint mini-batches
    per class.

    pair_weights is an optional probability vector of length n_classes * (n_classes - 1)
    ordered lexicographically by (a, b); None samples uniformly. If pools is given (a
    list of per-class arrays pools[c]), pooled and labels are ignored.

    Returns (x_a, x_a_prime, x_b, x_b_prime), each of shape (batch_size, d). Raises
    ValueError if either sampled class has fewer than 2 * batch_size examples."""
    k_pair, k_a, k_b = jax.random.split(rng_key, 3)

    if pair_weights is None:
        pair_id = int(jax.random.randint(k_pair, (), 0,
                                         n_classes * (n_classes - 1)))
    else:
        pair_id = int(jax.random.choice(k_pair, n_classes * (n_classes - 1),
                                        p=jnp.asarray(pair_weights)))
    a = pair_id // (n_classes - 1)
    b = pair_id % (n_classes - 1)
    if b >= a:
        b += 1  # skip b == a

    if pools is None:
        pool_a = pooled[labels == a]
        pool_b = pooled[labels == b]
    else:
        pool_a = pools[a]
        pool_b = pools[b]

    if pool_a.shape[0] < 2 * batch_size or pool_b.shape[0] < 2 * batch_size:
        raise ValueError(
            f"Need >= {2 * batch_size} examples per class for disjoint "
            f"within-class batches; got {pool_a.shape[0]} for class {a}, "
            f"{pool_b.shape[0]} for class {b}."
        )

    idx_a = jax.random.choice(k_a, pool_a.shape[0], (2 * batch_size,),
                              replace=False)
    idx_b = jax.random.choice(k_b, pool_b.shape[0], (2 * batch_size,),
                              replace=False)

    x_a       = pool_a[idx_a[:batch_size]]
    x_a_prime = pool_a[idx_a[batch_size:]]
    x_b       = pool_b[idx_b[:batch_size]]
    x_b_prime = pool_b[idx_b[batch_size:]]

    return x_a, x_a_prime, x_b, x_b_prime

def _project(embeddings, L):
    """Z = X @ L.T; squared-Euclidean on Z equals Mahalanobis cost ||L(u-v)||^2."""
    return np.asarray(embeddings @ np.asarray(L).T, dtype=np.float32)


def _tie_group_stats(dist, match, max_k):
    """Per-rank tie-group counts for one query chunk, used by mean_precision_at_k and
    retrieval_per_query to compute expected precision@k and AP@k averaged over all
    orderings of tied distances.

    dist has shape (b, N) (with self set to +inf when excluded) and match is a (b, N)
    float32 0/1 relevance mask. Returns (m, c, g, p) as (b, max_k) float32 tensors for
    ranks 0..max_k-1:
      m: items strictly closer than the rank's tie group
      c: relevant items among those m
      g: total items in the tie group across the full row
      p: relevant items in the tie group across the full row

    The tie group containing rank max_k - 1 may extend past max_k, so its counts come
    from a full-row pass at that boundary distance."""
    vals, idx = torch.topk(dist, max_k, dim=1, largest=False)   # sorted ascending by distance
    top_match = torch.gather(match, 1, idx)                     # (b, max_k)

    # boundary group (may straddle max_k): exact full-row reduction
    tau_last = vals[:, -1:]
    strictly_closer = dist < tau_last
    m_last = strictly_closer.float().sum(dim=1, keepdim=True)
    c_last = (strictly_closer.float() * match).sum(dim=1, keepdim=True)
    tied_last = dist == tau_last
    g_last = tied_last.float().sum(dim=1, keepdim=True)
    p_last = (tied_last.float() * match).sum(dim=1, keepdim=True)

    # every other group: exact run-length reduction within the block. group_start
    # (= m, block is a sorted prefix) is a running max of "index if new group,
    # else 0"; position 0 always starts a group, so it can't drop below the true start
    is_new_group = torch.ones_like(vals, dtype=torch.bool)
    is_new_group[:, 1:] = vals[:, 1:] != vals[:, :-1]
    idx_ar = torch.arange(max_k, device=dist.device).unsqueeze(0).expand_as(vals)
    marker = torch.where(is_new_group, idx_ar, torch.zeros_like(idx_ar))
    group_start = torch.cummax(marker, dim=1).values           # (b, max_k) long

    ones = torch.ones_like(top_match)
    g_at_start = torch.zeros_like(vals, dtype=top_match.dtype).scatter_add_(1, group_start, ones)
    p_at_start = torch.zeros_like(vals, dtype=top_match.dtype).scatter_add_(1, group_start, top_match)
    g_block = torch.gather(g_at_start, 1, group_start)
    p_block = torch.gather(p_at_start, 1, group_start)

    exclusive_cum = top_match.cumsum(dim=1) - top_match
    c_block = torch.gather(exclusive_cum, 1, group_start)
    m_block = group_start.to(top_match.dtype)

    is_last_group = group_start == group_start[:, -1:]
    m = torch.where(is_last_group, m_last.expand_as(m_block), m_block)
    c = torch.where(is_last_group, c_last.expand_as(c_block), c_block)
    g = torch.where(is_last_group, g_last.expand_as(g_block), g_block)
    p = torch.where(is_last_group, p_last.expand_as(p_block), p_block)
    return m, c, g, p


def _lexicographic_topk(dist, max_k):
    """Smallest max_k distances per row of dist (b, N), sorted by (distance, column
    index) ascending.

    Unlike torch.topk, breaks both boundary and interior distance ties deterministically
    by ascending column index. Used by knn_correct_per_query, which needs one concrete
    ranking. Returns (vals, idx), each of shape (b, max_k)."""
    N = dist.shape[1]
    vals, idx = torch.topk(dist, max_k, dim=1, largest=False)
    tau = vals[:, -1:]
    m = (dist < tau).sum(dim=1)                                   # (b,) exact, full row
    col = torch.arange(N, device=dist.device).unsqueeze(0).expand_as(dist)
    tie_key = torch.where(dist == tau, col, torch.full_like(col, N))
    boundary_idx = torch.topk(tie_key, max_k, dim=1, largest=False).values  # ascending tied column idx
    j = torch.arange(max_k, device=dist.device).unsqueeze(0).expand_as(vals)
    is_boundary = j >= m.unsqueeze(1)
    rel = (j - m.unsqueeze(1)).clamp(min=0)
    candidate = torch.gather(boundary_idx, 1, rel)
    idx_fixed = torch.where(is_boundary, candidate, idx)

    # (distance, index) sort: by index first (unique, plain sort is fine), then
    # STABLE sort by distance so ties keep ascending index order
    order1 = torch.argsort(idx_fixed, dim=1)
    vals_o1 = torch.gather(vals, 1, order1)
    idx_o1  = torch.gather(idx_fixed, 1, order1)
    order2 = torch.argsort(vals_o1, dim=1, stable=True)
    final_vals = torch.gather(vals_o1, 1, order2)
    final_idx  = torch.gather(idx_o1, 1, order2)
    return final_vals, final_idx


def mean_precision_at_k(embeddings, labels, L, k=5,
                        query_batch=2048):
    """Mean expected precision@k under L with self excluded, averaged over tie orderings
    (see _tie_group_stats).

    k may be an int or an iterable of ints; returns {k: precision}. Raises ValueError if
    any k exceeds N - 1. Resolve k = 0 (R-precision) with resolve_precision_ks first."""
    if np.isscalar(k):
        k_list = [int(k)]
    else:
        k_list = sorted({int(x) for x in k})
    labels_np = np.asarray(labels)
    Z = _project(embeddings, L)           # (N, d_out) float32
    N = Z.shape[0]
    available = N - 1                                  # self excluded
    bad = [kv for kv in k_list if kv > available]
    if bad:
        raise ValueError(
            f"mean_precision_at_k: k={bad} exceeds available neighbours "
            f"({available}) after self-exclusion (N={N}).")
    Zt = torch.tensor(Z, dtype=torch.float32, device=_TORCH_DEVICE)
    yt = torch.tensor(labels_np, dtype=torch.long, device=_TORCH_DEVICE)
    max_kk = max(k_list)
    sq_all = (Zt ** 2).sum(dim=1)                      # (N,)
    sum_prec = {kv: 0.0 for kv in k_list}
    query_batch = max(1, min(query_batch, _MAX_DIST_ELEMS // max(N, 1)))
    for chunk_start in range(0, N, query_batch):
        end = min(chunk_start + query_batch, N)
        Q = Zt[chunk_start:end]                                                 # (b, d)
        sq_q = (Q ** 2).sum(dim=1, keepdim=True)                                # (b, 1)
        dist = (sq_q + sq_all.unsqueeze(0) - 2.0 * (Q @ Zt.T)).clamp(min=0.0)  # (b, N)
        rows = torch.arange(end - chunk_start, device=_TORCH_DEVICE)
        dist[rows, chunk_start + rows] = float("inf")                           # exclude self
        yb = yt[chunk_start:end].unsqueeze(1)                                   # (b, 1)
        match = (yt.unsqueeze(0) == yb).float()                                 # (b, N)
        m, c, g, p = _tie_group_stats(dist, match, max_kk)
        k_arr = torch.arange(1, max_kk + 1, device=_TORCH_DEVICE, dtype=torch.float32).unsqueeze(0)
        prec = (c + (k_arr - m) * p / g) / k_arr                                # (b, max_kk)
        for kv in k_list:
            sum_prec[kv] += float(prec[:, kv - 1].sum().item())
    return {kv: sum_prec[kv] / N for kv in k_list}


def knn_correct_per_query(train_emb, train_lab, test_emb, test_lab, L, max_k,
                          n_classes=None, query_batch=2048):
    """Unweighted test-to-training k-NN correctness for k = 1..max_k.

    Excludes self when train_emb and test_emb are the same object. Distance ties are
    broken by ascending training index (see _lexicographic_topk), not averaged as in
    mean_precision_at_k. On a vote tie at k, the farthest neighbour is dropped and the
    vote repeats until one class wins.

    Returns (N_test, max_k) float32 array with 0/1 correctness for k in column k - 1.
    Raises ValueError if max_k exceeds the available neighbours."""
    y_train = np.asarray(train_lab)
    y_test = np.asarray(test_lab)

    Z_train = _project(train_emb, L)
    Z_test = _project(test_emb, L)

    n_train = Z_train.shape[0]
    same_set = train_emb is test_emb
    available = n_train - 1 if same_set else n_train
    if max_k > available:
        raise ValueError(
            f"max_k={max_k} exceeds the number of available neighbours ({available})."
        )

    C = int(y_train.max()) + 1 if n_classes is None else n_classes

    Ztr = torch.tensor(Z_train, dtype=torch.float32, device=_TORCH_DEVICE)
    Zte = torch.tensor(Z_test, dtype=torch.float32, device=_TORCH_DEVICE)
    ytr = torch.tensor(y_train, dtype=torch.long, device=_TORCH_DEVICE)
    yte = torch.tensor(y_test, dtype=torch.long, device=_TORCH_DEVICE)

    sq_train = (Ztr ** 2).sum(dim=1)
    classes = torch.arange(C, device=_TORCH_DEVICE)
    out = np.empty((len(y_test), max_k), dtype=np.float32)

    query_batch = max(1, min(query_batch, _MAX_DIST_ELEMS // max(n_train, 1)))
    for start in range(0, len(y_test), query_batch):
        end = min(start + query_batch, len(y_test))
        Q = Zte[start:end]

        sq_query = (Q ** 2).sum(dim=1, keepdim=True)
        sq_dist = (
            sq_query
            + sq_train.unsqueeze(0)
            - 2.0 * (Q @ Ztr.T)
        ).clamp(min=0.0)
        if same_set:
            rows = torch.arange(end - start, device=_TORCH_DEVICE)
            sq_dist[rows, start + rows] = float("inf")

        _, top_idx = _lexicographic_topk(sq_dist, max_k)
        top_labels = ytr[top_idx]

        class_mask = (
            top_labels.unsqueeze(-1) == classes
        ).to(torch.int32)

        cumulative_votes = class_mask.cumsum(dim=1)   # (b, max_k, C)

        # tie-back-off: on a vote tie at k, drop the farthest neighbour and
        # re-compare at k-1, k-2, ...; anything still tied goes to the lowest class
        # index. cand starts as the argmax classes at k and gets narrowed level by
        # level. position i is k=i+1; level i-d (clamped) = counts without the d farthest
        i_idx = torch.arange(max_k, device=_TORCH_DEVICE)
        cand = cumulative_votes == cumulative_votes.max(dim=2, keepdim=True).values
        for d in range(1, max_k):
            if bool((cand.sum(dim=2) <= 1).all()):
                break
            lev = (i_idx - d).clamp(min=0).view(1, max_k, 1).expand_as(cumulative_votes)
            votes_at_level = torch.gather(cumulative_votes, 1, lev)
            masked = torch.where(cand, votes_at_level, torch.full_like(votes_at_level, -1))
            level_max = masked.max(dim=2, keepdim=True).values
            cand = cand & (votes_at_level == level_max)
        # lowest remaining class index wins (weights C..1 are distinct)
        idx_weight = torch.arange(C, 0, -1, device=_TORCH_DEVICE).view(1, 1, C)
        predictions = (cand.to(torch.int32) * idx_weight).argmax(dim=2)

        out[start:end] = (
            predictions == yte[start:end].unsqueeze(1)
        ).float().cpu().numpy()

    return out


def retrieval_per_query(train_emb, train_lab, test_emb, test_lab, L, max_k,
                        metric, query_batch=2048):
    """Per-query expected precision@k or AP@k curves for k = 1..max_k.

    metric must be "precision" or "map". Excludes self when train_emb and test_emb are
    the same object. Averages over uniform random orderings of distance ties (see
    _tie_group_stats): precision@k uses the closed-form expectation, and "map" uses the
    McSherry-Najork (2008) expected-AP formula divided by min(relevant, k).

    Returns (N_test, max_k) float32 array with k in column k - 1. Raises ValueError if
    metric is invalid or max_k exceeds the available neighbours."""
    if metric not in ("precision", "map"):
        raise ValueError("metric must be 'precision' or 'map'")
    y_train, y_test = np.asarray(train_lab), np.asarray(test_lab)
    Z_train, Z_test = _project(train_emb, L), _project(test_emb, L)
    same_set = train_emb is test_emb
    available = len(Z_train) - 1 if same_set else len(Z_train)
    if max_k > available:
        raise ValueError(f"max_k={max_k} exceeds available neighbours ({available}).")
    Ztr = torch.tensor(Z_train, dtype=torch.float32, device=_TORCH_DEVICE)
    Zte = torch.tensor(Z_test, dtype=torch.float32, device=_TORCH_DEVICE)
    ytr = torch.tensor(y_train, dtype=torch.long, device=_TORCH_DEVICE)
    yte = torch.tensor(y_test, dtype=torch.long, device=_TORCH_DEVICE)
    sq_train = (Ztr ** 2).sum(dim=1)
    positions = torch.arange(1, max_k + 1, device=_TORCH_DEVICE, dtype=torch.float32)
    if metric == "map":
        n_lab = max(int(y_train.max()), int(y_test.max())) + 1
        counts = np.bincount(y_train, minlength=n_lab).astype(np.float32)
        relevant = counts[y_test] - (1.0 if same_set else 0.0)
    out = np.empty((len(y_test), max_k), dtype=np.float32)
    query_batch = max(1, min(query_batch, _MAX_DIST_ELEMS // max(len(Z_train), 1)))
    for start in range(0, len(y_test), query_batch):
        end = min(start + query_batch, len(y_test))
        Q = Zte[start:end]
        dist = ((Q ** 2).sum(dim=1, keepdim=True) + sq_train.unsqueeze(0)
                - 2.0 * (Q @ Ztr.T)).clamp(min=0.0)
        if same_set:
            rows = torch.arange(end - start, device=_TORCH_DEVICE)
            dist[rows, start + rows] = float("inf")
        match = (ytr.unsqueeze(0) == yte[start:end].unsqueeze(1)).float()   # (b, n_train)
        m, c, g, p = _tie_group_stats(dist, match, max_k)
        k_arr = positions.unsqueeze(0)
        if metric == "precision":
            values = (c + (k_arr - m) * p / g) / k_arr
        else:
            # McSherry-Najork (2008) expected AP under random tie order: term at k
            # is P(relevant) * E[precision@k | relevant], NOT precision@k * P(relevant)
            i_minus_1 = k_arr - m - 1.0
            term = (p / g) * (c + 1.0 + i_minus_1 * (p - 1.0) / torch.clamp(g - 1.0, min=1.0)) / k_arr
            numer = term.cumsum(dim=1)
            rel = torch.tensor(relevant[start:end], device=_TORCH_DEVICE).unsqueeze(1)
            values = numer / torch.minimum(rel, positions.unsqueeze(0)).clamp(min=1.0)
        out[start:end] = values.cpu().numpy()
    return out


def pca_projection(train_emb, d_out):
    """Fit PCA on train_emb and return a (d_out, d_in) float32 projection.

    Uses svd_solver="covariance_eigh" for an exact, deterministic subspace instead of
    sklearn's randomized fallback for small d_out / d_in."""
    from sklearn.decomposition import PCA
    X = np.array(train_emb)
    pca = PCA(n_components=d_out, svd_solver="covariance_eigh")
    pca.fit(X)
    return jnp.asarray(pca.components_, dtype=jnp.float32)


def resolve_precision_ks(precision_at_k, labels, n_classes, same_set=True):
    """Replace k = 0 with R and validate all k values against the pool in labels.

    R = max(1, min_c n_c - (1 if same_set else 0)), where the minimum is over nonempty
    classes in labels. It is the largest global k at which a perfect ranking attains
    precision@k = 1 for every query (exact per query when classes are balanced). Set
    same_set=True when queries exclude themselves from the pool, and False for
    cross-pool retrieval.

    Returns a sorted, deduplicated list of ints. Raises ValueError if labels is empty,
    or if any k is negative or exceeds the available neighbours."""
    labels_np = np.asarray(labels)
    counts = np.bincount(labels_np, minlength=n_classes)
    nonzero = counts[counts > 0]
    if len(nonzero) == 0:
        raise ValueError("resolve_precision_ks: labels contain no examples.")
    r = max(1, int(nonzero.min()) - (1 if same_set else 0))
    ks = sorted({r if int(k) == 0 else int(k) for k in np.atleast_1d(precision_at_k)})
    negative = [k for k in ks if k < 0]
    if negative:
        raise ValueError(f"resolve_precision_ks: k={negative} is negative; k must be >= 0 "
                         f"(0 = R-precision sentinel).")
    available = len(labels_np) - (1 if same_set else 0)
    bad = [k for k in ks if k > available]
    if bad:
        raise ValueError(
            f"resolve_precision_ks: k={bad} exceeds available neighbours "
            f"({available}) for this pool (same_set={same_set}, n={len(labels_np)}).")
    return ks


def validate_hyperparams(*, context="", **params):
    """Raise ValueError listing all out-of-domain hyperparameters at once.

    Checks any subset of: lr, epsilon, reg_lambda, within_floor, batch_size, n_passes,
    n_classes, d_out, max_iter, eval_frac, val_repeats, val_k, precision_at_k, n_seeds,
    val_by. Unknown names and None values are ignored. context prefixes the error
    message."""
    lr = params.get("lr")
    epsilon = params.get("epsilon")
    reg_lambda = params.get("reg_lambda")
    within_floor = params.get("within_floor")
    batch_size = params.get("batch_size")
    n_passes = params.get("n_passes")
    n_classes = params.get("n_classes")
    d_out = params.get("d_out")
    max_iter = params.get("max_iter")
    eval_frac = params.get("eval_frac")
    val_repeats = params.get("val_repeats")
    val_k = params.get("val_k")
    precision_at_k = params.get("precision_at_k")
    n_seeds = params.get("n_seeds")
    val_by = params.get("val_by")

    errors = []
    if lr is not None and not lr > 0:
        errors.append(f"lr={lr!r} (must be > 0)")
    if epsilon is not None and not epsilon > 0:
        errors.append(f"epsilon={epsilon!r} (must be > 0)")
    if reg_lambda is not None and not reg_lambda >= 0:
        errors.append(f"reg_lambda={reg_lambda!r} (must be >= 0; negative rewards "
                      f"drifting away from the regularization anchor)")
    if within_floor is not None and not within_floor >= 0:
        errors.append(f"within_floor={within_floor!r} (must be >= 0; negative "
                      f"floor is meaningless since within-divergence is already "
                      f"nonnegative). within_floor=0 does not disable flooring -- "
                      f"the effective floor is always max(within_floor, _DIVERGENCE_FLOOR)")
    if batch_size is not None and not batch_size >= 1:
        errors.append(f"batch_size={batch_size!r} (must be >= 1)")
    if n_passes is not None and not n_passes > 0:
        errors.append(f"n_passes={n_passes!r} (must be > 0)")
    if n_classes is not None and not n_classes >= 2:
        errors.append(f"n_classes={n_classes!r} (must be >= 2)")
    if d_out is not None and not d_out >= 0:
        errors.append(f"d_out={d_out!r} (must be >= 0; 0 = full rank)")
    if max_iter is not None and not max_iter >= 1:
        errors.append(f"max_iter={max_iter!r} (must be >= 1)")
    if eval_frac is not None and not (0 <= eval_frac < 1):
        errors.append(f"eval_frac={eval_frac!r} (must be in [0, 1))")
    if val_repeats is not None and not val_repeats >= 1:
        errors.append(f"val_repeats={val_repeats!r} (must be >= 1)")
    if n_seeds is not None and not n_seeds >= 1:
        errors.append(f"n_seeds={n_seeds!r} (must be >= 1)")
    if val_by is not None and val_by not in ("loss", "precision"):
        errors.append(f"val_by={val_by!r} (must be 'loss' or 'precision')")
    if val_k is not None and val_k < 0:
        errors.append(f"val_k={val_k!r} (must be >= 0; 0 = R-precision sentinel)")
    if precision_at_k is not None:
        bad_ks = [int(k) for k in np.atleast_1d(precision_at_k) if int(k) < 0]
        if bad_ks:
            errors.append(f"precision_at_k={bad_ks} (each must be >= 0; "
                          f"0 = R-precision sentinel)")

    if errors:
        prefix = f"{context}: " if context else ""
        raise ValueError(f"{prefix}invalid hyperparameter(s): " + "; ".join(errors))


def stratified_split(labels, n_classes, frac, seed):
    """Stratified train/holdout split taking round(n_c * frac) items per class into
    held_idx.

    Deterministic in (labels, n_classes, frac, seed). Returns shuffled, disjoint
    (train_idx, held_idx) index arrays covering classes 0..n_classes-1."""
    rng = np.random.default_rng(seed)
    labels_np = np.asarray(labels)
    train_parts, held_parts = [], []
    for c in range(n_classes):
        idx_c = rng.permutation(np.where(labels_np == c)[0])
        n_c = int(round(len(idx_c) * frac))
        held_parts.append(idx_c[:n_c])
        train_parts.append(idx_c[n_c:])
    train_idx = rng.permutation(np.concatenate(train_parts))
    held_idx = rng.permutation(np.concatenate(held_parts))
    return train_idx, held_idx

class NonFiniteEvaluation(ValueError):
    """Raised by _check_precision_finite when L, projected embeddings, or precision is
    non-finite. Caught in run_experiment to mark the checkpoint invalid."""


def _check_precision_finite(L, emb, lab, k):
    """Return mean_precision_at_k(emb, lab, L, k=k)[k], raising NonFiniteEvaluation if
    L, the projected embeddings, or the result is non-finite."""
    L_np = np.asarray(L)
    if not np.all(np.isfinite(L_np)):
        raise NonFiniteEvaluation("L is not finite")
    Z = np.asarray(emb) @ L_np.T
    if not np.all(np.isfinite(Z)):
        raise NonFiniteEvaluation("projected validation embeddings are not finite")
    val = mean_precision_at_k(emb, lab, L, k=k)[k]
    if not np.isfinite(val):
        raise NonFiniteEvaluation("computed precision metric is not finite")
    return val


def run_experiment(name, pooled, labels, d_in,
                   n_passes=10, batch_size=128, lr=5e-4,
                   epsilon=0.05, reg_lambda=0.01, within_floor=1e-6,
                   eval_frac=0.1, eval_batch_size=None, val_repeats=4,
                   n_classes=2, max_iter=100, seed=0,
                   d_out=0, save_L_path=None,
                   test_pooled=None, test_labels=None,
                   save_run_data=False,
                   precision_at_k=10,
                   val_by="loss", val_k=10,
                   L_init=None, split_seed=None, diag_seed=None, batch_seed=None):
    """Train a Mahalanobis projection L for one model and seed.

    Key arguments:
      - n_passes: sets the applied-update budget n_updates = ceil(n_train * n_passes /
        (4 * batch_size)), since each update draws four batches of batch_size. Batches
        are redrawn at every attempt, so one pass does not visit every document once;
        n_passes only sets n_updates and the exponential learning-rate decay horizon.
      - L_init: optional (d_out, d_in) array used as initialization, regularization
        anchor, and update-0 checkpoint. Defaults to PCA on the training split when
        d_out < d_in, or the identity when d_out is 0 or >= d_in.
      - split_seed, diag_seed, batch_seed: independent seeds, each defaulting to seed.
        split_seed sets the train/val stratified split (and default PCA init), diag_seed
        sets the fixed training and validation batches, and batch_seed sets the
        per-attempt training draws.
      - val_by: "loss" minimizes validation_loss_contrastive on the validation split;
        "precision" maximizes mean_precision_at_k at val_k (0 = R-precision on the
        validation split; see resolve_precision_ks).
      - val_repeats: number of independent repeats (>= 1) in the fixed validation
        batches used when val_by="loss" (ignored when val_by="precision"). Fixed once
        per run from diag_seed so checkpoint differences reflect L alone. Each
        checkpoint runs 3 * val_repeats * (2P + K) Sinkhorn solves, where K = n_classes
        and P = K * (K - 1) / 2.
      - precision_at_k: int or list of ints for final evaluation (0 = R-precision on the
        final evaluation pool, self excluded; also checked against the training pool).

    Data roles and checkpoints (log_every = n_updates // 10, kept between 1 and 100):
      - Training diagnostic (eval_* in run_data): validation_loss_contrastive on the
        same training batches every time (batch size eval_batch_size, defaulting to
        batch_size), logged at update 0, after the first attempt, and every log_every
        applied updates. Never used for model selection.
      - Validation (val_* in run_data): when eval_frac > 0, evaluated on the holdout at
        update 0 and every log_every applied updates. A checkpoint is valid iff
        all_converged and all_valid hold for val_by="loss", or L, projected embeddings,
        and precision are finite for val_by="precision". Invalid checks are excluded
        from selection. The best valid checkpoint (strict improvement; ties keep the
        earlier one) is restored at the end. If none beats L_init, L_init is kept.
      - Final evaluation: within-split precision_at_k (self excluded) on test_pooled and
        test_labels if provided (final_eval_split="test"), else on the validation split
        (final_eval_split="validation", optimistic because it reuses selection data).
        Raises ValueError if neither test data nor eval_frac > 0 is given.

    Skipped updates and aborts:
      - An attempt is applied only if between and within are finite and strictly
        positive, loss is finite, mean_converged >= 0.6 (2*_SINKHORN_MIN_CONVERGED_FRAC,
        at least 8 of 12 solves), and apply_grads_checked finds finite gradients and
        candidate state. Otherwise the attempt is skipped: L, opt_state, the
        learning-rate schedule, and n_updates_applied do not change.
      - A skip with valid divergences and mean_converged in [0.3, 0.6) neither
        increments nor resets the failure streak and is not counted in skip_counts. Any
        other skip increments both; an applied update resets the streak to 0.
      - Raises SinkhornNotSinkhorning immediately on a non-finite loss (with valid
        divergences), after _SINKHORN_FAIL_LIMIT (100) consecutive failures, or after
        _VAL_INVALID_LIMIT (100) consecutive invalid validation checks.
      - Reaching _MAX_ATTEMPT_FACTOR * n_updates (2 * n_updates) attempts stops training
        early without aborting, then restores best_L and runs final evaluation.

    Saves restored L to save_L_path if given. Returns (results_after, run_data), where
    results_after maps each resolved k to final evaluation precision and run_data is a
    dict of NumPy arrays (empty when save_run_data is False)."""
    validate_hyperparams(
        context=name, lr=lr, epsilon=epsilon, reg_lambda=reg_lambda,
        within_floor=within_floor, batch_size=batch_size, n_passes=n_passes,
        n_classes=n_classes, d_out=d_out,
        max_iter=max_iter,
        eval_frac=eval_frac, val_repeats=val_repeats, val_k=val_k,
        precision_at_k=precision_at_k, val_by=val_by,
    )

    _split_seed = seed if split_seed is None else split_seed
    _diag_seed  = seed if diag_seed  is None else diag_seed
    _batch_seed = seed if batch_seed is None else batch_seed

    labels_np = np.asarray(labels)
    train_idx, eval_idx = stratified_split(labels_np, n_classes, eval_frac, _split_seed)
    n_train, n_eval = len(train_idx), len(eval_idx)

    # n_passes is the only budget knob (4 batches per step, see
    # sample_class_pair_with_within); log_every follows from n_updates, not vice versa
    n_updates = int(np.ceil(n_train * n_passes / (4 * batch_size)))
    log_every = min(max(1, n_updates // 10), 100)

    train_emb = pooled[train_idx]
    train_lab = labels[train_idx]
    eval_emb  = pooled[eval_idx]
    eval_lab  = labels[eval_idx]

    # test split if given, else val split (optimistic, it's the selection data).
    # never let a None pool reach evaluation
    if test_pooled is not None and test_labels is not None:
        final_emb, final_lab, final_split = test_pooled, test_labels, "test"
    elif n_eval > 0:
        final_emb, final_lab, final_split = eval_emb, eval_lab, "validation"
        print(f"  [Warning] {name}: no test data provided; final evaluation falls back to "
              f"the validation split ({n_eval} examples) -- the SAME split used for best-L "
              f"selection. This number is optimistic, not a held-out test "
              f"result; it is reported/saved under final_eval_split='validation'.")
    else:
        raise ValueError(
            f"{name}: no test data (test_pooled/test_labels) and eval_frac=0, so there is no "
            f"validation split either -- there is no data left for final evaluation. Pass "
            f"test_pooled/test_labels, or set eval_frac > 0.")

    # resolve k=0 / validate against the actual final-eval pool (self excluded),
    # not the pre-split pool -- same pool [After] retrieves from
    precision_at_k = resolve_precision_ks(precision_at_k, final_lab, n_classes, same_set=True)
    # train pool can have a different (usually larger) R; check k fits now, not
    # after a full training run
    _bad_train_k = [k for k in precision_at_k if k > n_train - 1]
    if _bad_train_k:
        raise ValueError(
            f"{name}: precision_at_k={_bad_train_k} (resolved against the final eval pool) "
            f"exceeds available neighbours ({n_train - 1}) in the training pool "
            f"(n_train={n_train}); the training-side precision diagnostic cannot be computed "
            f"at this k.")

    split_str = f"train={n_train}, val={n_eval}, final_eval={len(final_lab)} ({final_split})"

    if val_by == "precision" and n_eval > 0:
        val_k = resolve_precision_ks(val_k, eval_lab, n_classes, same_set=True)[0]

    if d_out == 0:
        d_out = d_in
        rank_str = "full"
    elif d_out > d_in:
        print(f"  [Warning] d_out={d_out} exceeds data dimension d_in={d_in}; "
              f"defaulting to full rank.")
        d_out = d_in
        rank_str = "full"
    elif d_out == d_in:
        rank_str = "full"
    else:
        rank_str = f"d_out={d_out}"

    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"  d_in={d_in}, d_out={d_out} ({rank_str})")
    print(f"  updates={n_updates}, batch_size={batch_size}, max_iters={max_iter}")
    print(f"  lr={lr}")
    print(f"  eps={epsilon}, threshold={_SINKHORN_THRESHOLD}, "
          f"reg_lambda={reg_lambda}, within_floor={within_floor}")
    print(f"  val_by={val_by}" + (f", val_k={val_k}" if val_by != "loss" else "")
          + (f", val_repeats={val_repeats}" if val_by == "loss" else ""))
    print(f"  n_classes={n_classes}, {split_str}")
    print(f"  seeds: split={_split_seed}, diag={_diag_seed}, batch={_batch_seed}")
    print(f"{'=' * 60}")

    if L_init is None:
        if d_out < d_in:
            # post-split train_emb only, so val never leaks into the init / reg anchor
            print(f"  [PCA init] fitting PCA(d_out={d_out}) on train_emb.shape={tuple(train_emb.shape)}")
            L_init = pca_projection(train_emb, d_out)
        else:
            L_init = init_L(d_out, d_in)
    else:
        L_init = jnp.asarray(L_init, dtype=jnp.float32)
        if L_init.shape != (d_out, d_in):
            raise ValueError(f"L_init has shape {L_init.shape}; expected {(d_out, d_in)}")
        
    L= L_init.copy()
    
    optimizer = make_optimizer(lr=lr, steps=n_updates)
    opt_state = optimizer.init(L)

    if eval_batch_size is None:
        eval_batch_size = batch_size
    rng_eval = jax.random.key(_diag_seed + 1000)
    class_batches_eval = sample_all_class_batches_paired(
        train_emb, train_lab, eval_batch_size, rng_eval, n_classes=n_classes
    )

    # fixed val bank only needed for val_by="loss"; "precision" scores the whole
    # eval split directly (mean_precision_at_k)
    val_lab_np = np.asarray(eval_lab)
    val_class_counts = [int((val_lab_np == c).sum()) for c in range(n_classes)]
    min_val_class = min(val_class_counts) if val_class_counts else 0
    val_batch_size = min(eval_batch_size, min_val_class // 2)
    stop_by_loss = (val_by == "loss")
    val_loss_available = n_eval > 0 and val_batch_size >= 1
    val_enabled = n_eval > 0 and (val_loss_available if stop_by_loss else True)
    if stop_by_loss and val_loss_available:
        rng_val = jax.random.key(_diag_seed + 1500)
        # R independent repeats, fixed for the whole run (see sample_validation_bank)
        class_batches_val = sample_validation_bank(
            eval_emb, eval_lab, val_batch_size, rng_val, n_classes, val_repeats
        )
    else:
        class_batches_val = None

    def _evaluate_selection(L_cur):
        """Evaluate the selection criterion at L_cur; requires val_enabled.

        Returns (valid, stop_val, metric_val, conv_frac, reason). stop_val is NaN when
        invalid. metric_val is precision (or NaN if invalid) when val_by == "precision"
        and None otherwise. conv_frac is the converged fraction of validation Sinkhorn
        solves when val_by == "loss" and None otherwise. reason describes the failure
        when valid is False, else ""."""
        metric_val = None
        conv_frac = None
        if val_by == "precision":
            try:
                metric_val = float(_check_precision_finite(L_cur, eval_emb, eval_lab, val_k))
            except NonFiniteEvaluation as e:
                return False, float("nan"), float("nan"), None, str(e)
        if stop_by_loss:
            (v_loss, _, _, _, _, v_conv_frac, v_conv_all, v_valid) = validation_loss_contrastive(
                L_cur, L_init, class_batches_val, reg_lambda, epsilon, max_iter, _SINKHORN_THRESHOLD,
                within_floor=within_floor,
            )
            conv_frac = float(v_conv_frac)
            if not (bool(v_conv_all) and bool(v_valid)):
                return (False, float("nan"), metric_val, conv_frac,
                       "non-converged, non-finite, or nonpositive validation divergence")
            stop_val = float(v_loss)
        else:
            stop_val = metric_val
        return True, stop_val, metric_val, conv_frac, ""

    n_pairs = n_classes * (n_classes - 1) // 2
    print(f"\n  Training L on {n_train} sentences "
          f"(training-split diagnostic: mean Sinkhorn div. over {n_pairs} between-class pair"
          f"{'s' if n_pairs != 1 else ''} and {n_classes} within-class pair"
          f"{'s' if n_classes != 1 else ''}, fixed batches of {eval_batch_size}/class, drawn "
          f"from the TRAIN split -- see 'eval_*' fields in run_data; this is a training "
          f"diagnostic, never validation or model selection)...")
    rng = jax.random.key(_batch_seed + 2000)

    sinkhorn_fail_count = 0
    n_val_invalid_count = 0
    n_updates_attempted = 0
    n_updates_applied = 0
    n_updates_skipped = 0
    skip_counts = {"nonpositive_divergence": 0, "between_cross": 0, "between_self": 0,
                  "within_cross": 0, "within_self": 0, "nonfinite_grad": 0, "nonfinite_update": 0}

    loss0, between0, within0, reg0, iters0, converged0, _, _ = validation_loss_contrastive(
        L, L_init, class_batches_eval[None], reg_lambda, epsilon, max_iter,
        threshold=_SINKHORN_THRESHOLD, within_floor=within_floor,
    )
    ratio0 = float(between0) / max(float(within0), 1e-12)

    minimize = (val_by == "loss")  # loss: lower = better; metrics: higher = better
    best_stop_val = float('inf') if minimize else float('-inf')
    best_L = L.copy()

    # score L_init (update 0) and seed best_stop_val/best_L. if invalid, best stays at
    # the sentinel so any later valid checkpoint wins; if nothing beats it, the
    # restored L is exactly L_init
    val0_metric_str = ""
    if val_enabled:
        valid0, stop_val0, metric_val0, conv_frac0, reason0 = _evaluate_selection(L)
        if valid0:
            best_stop_val = stop_val0
            best_L = L.copy()
            val0_metric_str = (f" | val loss={stop_val0:+.4f}" if val_by == "loss"
                               else f" | val precision@{val_k}={metric_val0:.4f}")
        else:
            n_val_invalid_count += 1
            val0_metric_str = f" | [invalid val check at update 0: {reason0}]"
    else:
        valid0, stop_val0, metric_val0, conv_frac0 = None, None, None, None

    print(f"    Update    0/{n_updates} | "
          f"loss={float(loss0):+.4f} | "
          f"between={float(between0):+.4f} | "
          f"within={float(within0):+.4f} | "
          f"ratio={ratio0:.3f} | "
          f"reg={float(reg0):.4f} | "
          f"iters={float(iters0):.1f} | "
          f"conv={float(converged0):.2f}{val0_metric_str}")

    if save_run_data:
        _rd_train_updates, _rd_train_loss, _rd_train_between = [], [], []
        _rd_train_within, _rd_train_ratio, _rd_train_reg = [], [], []
        _rd_train_iters, _rd_train_applied = [], []
        _rd_train_applied_cum = []
        _rd_train_between_cross_conv, _rd_train_between_self_conv = [], []
        _rd_train_within_cross_conv, _rd_train_within_self_conv = [], []
        _rd_eval_updates, _rd_eval_loss, _rd_eval_between = [], [], []
        _rd_eval_within, _rd_eval_ratio, _rd_eval_reg = [], [], []
        _rd_eval_iters, _rd_eval_converged = [], []
        _rd_val_updates, _rd_val_loss, _rd_val_valid, _rd_val_converged = [], [], [], []
        _rd_eval_updates.append(0)
        _rd_eval_loss.append(float(loss0))
        _rd_eval_between.append(float(between0))
        _rd_eval_within.append(float(within0))
        _rd_eval_ratio.append(ratio0)
        _rd_eval_reg.append(float(reg0))
        _rd_eval_iters.append(float(iters0))
        _rd_eval_converged.append(float(converged0))
        if val_enabled:
            _rd_val_updates.append(0)
            _rd_val_loss.append(stop_val0 if valid0 else float("nan"))
            _rd_val_valid.append(1.0 if valid0 else 0.0)
            _rd_val_converged.append(conv_frac0 if conv_frac0 is not None else float("nan"))

    t0 = time.time()

    pool_by_class = [train_emb[train_lab == c] for c in range(n_classes)]  # O(N) gather once, not every step

    # budget counts APPLIED steps, not attempts (skips don't advance Adam's
    # schedule or L). retry until the budget is met or the attempt cap is hit;
    # _SINKHORN_FAIL_LIMIT is the separate guard for genuinely pathological runs
    max_attempts = n_updates * _MAX_ATTEMPT_FACTOR
    while n_updates_applied < n_updates and n_updates_attempted < max_attempts:
        rng, key = jax.random.split(rng)

        x_a, x_a_prime, x_b, x_b_prime = sample_class_pair_with_within(
            train_emb, train_lab, batch_size, key, n_classes=n_classes, pools=pool_by_class
        )

        (_step_loss, _step_grads, _step_between, _step_within, _step_reg,
         _bcc, _bsc, _wcc, _wsc, _step_iters, _step_mean_converged) = train_grads(
            L, L_init, x_a, x_a_prime, x_b, x_b_prime,
            reg_lambda, epsilon, max_iter, _SINKHORN_THRESHOLD,
            within_floor=within_floor,
        )

        _iters_f = float(_step_iters)
        _bcc_f, _bsc_f, _wcc_f, _wsc_f = float(_bcc), float(_bsc), float(_wcc), float(_wsc)
        _between_f, _within_f = float(_step_between), float(_step_within)
        n_updates_attempted += 1

        # log floors are purely numerical, so a collapsed/non-finite between/within
        # invalidates the step before convergence is even looked at. checked first so
        # a bad divergence never reaches apply_grads_checked
        _step_div_valid = (np.isfinite(_between_f) and np.isfinite(_within_f)
                          and _between_f > 0.0 and _within_f > 0.0)

        if _step_div_valid:
            # NaN/Inf only gets past the log floors via reg (jnp.maximum(NaN, .) = NaN);
            # abort now instead of waiting out the fail counter
            if not np.isfinite(float(_step_loss)):
                raise SinkhornNotSinkhorning(
                    f"{name}: non-finite loss at attempt {n_updates_attempted} "
                    f"({n_updates_applied} applied so far); aborting this run.")

        # apply iff divergences are valid and >= 2*_SINKHORN_MIN_CONVERGED_FRAC (0.6) of the
        # 12 solves converged. [0.3, 0.6) is a skip but NOT a failure; only <0.3, a
        # nonpositive/non-finite divergence, or non-finite grads/candidate from
        # apply_grads_checked count toward _SINKHORN_FAIL_LIMIT. a skip leaves
        # (L, opt_state) bit-for-bit unchanged (apply_grads_checked is atomic)
        _step_converged_enough = _step_div_valid and float(_step_mean_converged) >= 2 * _SINKHORN_MIN_CONVERGED_FRAC
        _step_conv_failure = _step_div_valid and float(_step_mean_converged) < _SINKHORN_MIN_CONVERGED_FRAC
        _step_applied = False
        _step_skip_reason = None
        if _step_converged_enough:
            _ok, _L_cand, _opt_state_cand, _reason_code = apply_grads_checked(
                L, opt_state, optimizer, _step_grads)
            if bool(_ok):
                L, opt_state = _L_cand, _opt_state_cand
                n_updates_applied += 1
                sinkhorn_fail_count = 0
                _step_applied = True
            else:
                _step_skip_reason = "nonfinite_grad" if int(_reason_code) == 0 else "nonfinite_update"

        if not _step_applied:
            n_updates_skipped += 1
            # middle-band skip ([0.3, 0.6)) is just a skip: doesn't increment or reset
            # sinkhorn_fail_count and isn't in skip_counts, which only track failures
            if _step_skip_reason is not None or _step_conv_failure or not _step_div_valid:
                sinkhorn_fail_count += 1
                if _step_skip_reason is not None:
                    skip_counts[_step_skip_reason] += 1
                elif not _step_div_valid:
                    skip_counts["nonpositive_divergence"] += 1
                else:
                    for _bucket, _f in (("between_cross", _bcc_f), ("between_self", _bsc_f),
                                        ("within_cross", _wcc_f), ("within_self", _wsc_f)):
                        if _f < 1.0:
                            skip_counts[_bucket] += 1
                if sinkhorn_fail_count >= _SINKHORN_FAIL_LIMIT:
                    _cause = (_step_skip_reason or ("nonpositive/non-finite divergence" if not _step_div_valid
                                                    else "Sinkhorn non-convergence"))
                    raise SinkhornNotSinkhorning(
                        f"{name}: training isn't making progress ({sinkhorn_fail_count} consecutive "
                        f"skipped updates -- cause: {_cause}; last update's between={_between_f:.4g}, "
                        f"within={_within_f:.4g}, mean_converged={float(_step_mean_converged):.2f} "
                        f"(< {_SINKHORN_MIN_CONVERGED_FRAC}), per-bucket convergence fractions: "
                        f"between_cross={_bcc_f:.2f}, between_self={_bsc_f:.2f}, "
                        f"within_cross={_wcc_f:.2f}, within_self={_wsc_f:.2f}). Aborting this run.")

        if save_run_data:
            _rd_train_updates.append(n_updates_attempted)
            _rd_train_loss.append(float(_step_loss))
            _rd_train_between.append(float(_step_between))
            _rd_train_within.append(float(_step_within))
            _rd_train_ratio.append(float(_step_between) / max(float(_step_within), 1e-12))
            _rd_train_reg.append(float(_step_reg))
            _rd_train_iters.append(_iters_f)
            _rd_train_applied.append(1.0 if _step_applied else 0.0)
            _rd_train_applied_cum.append(n_updates_applied)
            _rd_train_between_cross_conv.append(_bcc_f)
            _rd_train_between_self_conv.append(_bsc_f)
            _rd_train_within_cross_conv.append(_wcc_f)
            _rd_train_within_self_conv.append(_wsc_f)

        # checkpoint every log_every APPLIED updates (never on a skip), plus always on
        # the first attempt (reproduces the update-0 diagnostic)
        _is_checkpoint = (_step_applied and n_updates_applied % log_every == 0) or n_updates_attempted == 1
        if _is_checkpoint:
            loss_e, between_e, within_e, reg_e, iters_e, converged_e, _, _ = validation_loss_contrastive(
                L, L_init, class_batches_eval[None], reg_lambda, epsilon, max_iter, _SINKHORN_THRESHOLD,
                within_floor=within_floor,
            )
            ratio_e = float(between_e) / max(float(within_e), 1e-12)
            elapsed = time.time() - t0

            if save_run_data:
                _rd_eval_updates.append(n_updates_attempted)
                _rd_eval_loss.append(float(loss_e))
                _rd_eval_between.append(float(between_e))
                _rd_eval_within.append(float(within_e))
                _rd_eval_ratio.append(ratio_e)
                _rd_eval_reg.append(float(reg_e))
                _rd_eval_iters.append(float(iters_e))
                _rd_eval_converged.append(float(converged_e))

            val_metric_str = ""
            # select only on applied steps, not on the forced first-attempt diagnostic
            if val_enabled and _step_applied and n_updates_applied % log_every == 0:
                valid, stop_val, metric_val, conv_frac, reason = _evaluate_selection(L)

                if save_run_data:
                    _rd_val_updates.append(n_updates_attempted)
                    _rd_val_loss.append(stop_val if valid else float("nan"))
                    _rd_val_valid.append(1.0 if valid else 0.0)
                    _rd_val_converged.append(conv_frac if conv_frac is not None else float("nan"))

                if valid:
                    n_val_invalid_count = 0
                    if val_by == "loss":
                        val_metric_str = f" | val loss={stop_val:+.4f}"
                    else:
                        val_metric_str = f" | val precision@{val_k}={metric_val:.4f}"

                    improved = (stop_val < best_stop_val) if minimize else (stop_val > best_stop_val)
                    if improved:
                        best_stop_val = stop_val
                        best_L = L.copy()
                else:
                    n_val_invalid_count += 1
                    val_metric_str = f" | [invalid val check: {reason}]"
                    if n_val_invalid_count >= _VAL_INVALID_LIMIT:
                        raise SinkhornNotSinkhorning(
                            f"{name}: validation checkpoint invalid for {n_val_invalid_count} "
                            f"consecutive checks (last reason: {reason}). Aborting this run.")

            _skip_str = f" | skip={n_updates_skipped}/{n_updates_attempted}" if n_updates_skipped else ""
            print(f"    Update {n_updates_applied:4d}/{n_updates} | "
                  f"loss={float(loss_e):+.4f} | "
                  f"between={float(between_e):+.4f} | "
                  f"within={float(within_e):+.4f} | "
                  f"ratio={ratio_e:.3f} | "
                  f"reg={float(reg_e):.4f} | "
                  f"iters={float(iters_e):.1f} | "
                  f"conv={float(converged_e):.2f} | "
                  f"{elapsed:.1f}s{val_metric_str}{_skip_str}")

    if n_updates_applied < n_updates and n_updates_attempted >= max_attempts:
        print(f"  [Warning] {name}: reached the attempt cap ({max_attempts} = "
              f"{_MAX_ATTEMPT_FACTOR}x n_updates) with only {n_updates_applied}/{n_updates} "
              f"applied updates ({n_updates_skipped} skipped of {n_updates_attempted} attempted). "
              f"Proceeding to best-L restoration and final evaluation on the applied updates "
              f"reached so far -- this run did not consume its full optimizer-step budget.")

    print(f"\n  [Sinkhorn convergence] attempted={n_updates_attempted}, "
          f"applied={n_updates_applied}, skipped={n_updates_skipped} "
          f"({n_updates_skipped / max(n_updates_attempted, 1):.1%}) | skip counts by bucket: "
          f"nonpositive_divergence={skip_counts['nonpositive_divergence']}, "
          f"between_cross={skip_counts['between_cross']}, between_self={skip_counts['between_self']}, "
          f"within_cross={skip_counts['within_cross']}, within_self={skip_counts['within_self']}, "
          f"nonfinite_grad={skip_counts['nonfinite_grad']}, "
          f"nonfinite_update={skip_counts['nonfinite_update']} | "
          f"threshold={_SINKHORN_THRESHOLD:.1e}, max_iter={max_iter} | "
          f"invalid val checks={n_val_invalid_count if val_enabled else 0} (consecutive, at end of run)")

    if val_enabled:
        L = best_L
        print(f"  [Restored best L (val {val_by}={best_stop_val:.4f})]")

    val_metric_name = "loss" if val_by == "loss" else f"precision@{val_k}"

    # k already resolved against the final pool (resolve_precision_ks, same_set=True)
    prec_train = mean_precision_at_k(train_emb, train_lab, L, k=precision_at_k)
    # within-split (query = DB = final_emb, self excluded via object identity).
    # test->training cross-pool numbers live in eval_learned_metric.py
    prec_final_curve = retrieval_per_query(
        final_emb, final_lab, final_emb, final_lab, L,
        max(precision_at_k), "precision")
    results_after = {kv: float(prec_final_curve[:, kv - 1].mean()) for kv in precision_at_k}
    lines = [f"@{kv}: train={prec_train[kv]:.3%}, {final_split}={results_after[kv]:.3%}"
             for kv in sorted(results_after)]
    print(f"\n  [After]  precision — " + "  ".join(lines))

    if save_L_path is not None:
        np.save(save_L_path, np.array(L))
        print(f"  Saved L to {save_L_path}")

    if save_run_data:
        run_data = {
            "train_updates":  np.array(_rd_train_updates),
            "train_loss":    np.array(_rd_train_loss),
            "train_between": np.array(_rd_train_between),
            "train_within":  np.array(_rd_train_within),
            "train_ratio":   np.array(_rd_train_ratio),
            "train_reg":       np.array(_rd_train_reg),
            "train_iters":     np.array(_rd_train_iters),
            "train_applied":   np.array(_rd_train_applied),
            "train_applied_cum": np.array(_rd_train_applied_cum),  # applied count at each attempt, maps attempt idx -> applied idx
            "train_between_cross_conv": np.array(_rd_train_between_cross_conv),
            "train_between_self_conv":  np.array(_rd_train_between_self_conv),
            "train_within_cross_conv":  np.array(_rd_train_within_cross_conv),
            "train_within_self_conv":   np.array(_rd_train_within_self_conv),
            "eval_updates":     np.array(_rd_eval_updates),
            "eval_loss":     np.array(_rd_eval_loss),
            "eval_between":  np.array(_rd_eval_between),
            "eval_within":   np.array(_rd_eval_within),
            "eval_ratio":    np.array(_rd_eval_ratio),
            "eval_reg":       np.array(_rd_eval_reg),
            "eval_iters":     np.array(_rd_eval_iters),
            "eval_converged": np.array(_rd_eval_converged),
            "val_updates":     np.array(_rd_val_updates),
            "val_loss":      np.array(_rd_val_loss),
            "val_valid":     np.array(_rd_val_valid),       # 1.0 if selection value was usable
            "val_converged": np.array(_rd_val_converged),    # frac of val solves converged, NaN for precision
            "n_val_checks_invalid": np.array(int(sum(1.0 - v for v in _rd_val_valid))),
            "val_repeats":   np.array(val_repeats),
            "val_metric_name": np.array(val_metric_name),
            "final_eval_split": np.array(final_split),
            "sinkhorn_threshold": np.array(_SINKHORN_THRESHOLD),
            "sinkhorn_max_iter": np.array(max_iter),
            "n_updates_target": np.array(n_updates),  # applied-step budget; n_updates_applied < this = truncated run
            "n_updates_attempted": np.array(n_updates_attempted),
            "n_updates_applied": np.array(n_updates_applied),
            "n_updates_skipped": np.array(n_updates_skipped),
            "n_skipped_nonpositive_divergence": np.array(skip_counts["nonpositive_divergence"]),
            "n_skipped_between_cross": np.array(skip_counts["between_cross"]),
            "n_skipped_between_self": np.array(skip_counts["between_self"]),
            "n_skipped_within_cross": np.array(skip_counts["within_cross"]),
            "n_skipped_within_self": np.array(skip_counts["within_self"]),
            "n_skipped_nonfinite_grad": np.array(skip_counts["nonfinite_grad"]),
            "n_skipped_nonfinite_update": np.array(skip_counts["nonfinite_update"]),
        }
    else:
        run_data = {}

    return (results_after, run_data)

def run_experiment_multi_seed(name, pooled, labels, d_in, n_seeds=5, save_L_dir=None,
                              test_pooled=None, test_labels=None,
                              save_run_data=False, save_run_data_dir=None, **kwargs):
    """Run run_experiment for seeds 0..n_seeds-1 and report paired per-seed baselines.

    For each seed, full-rank identity and PCA (rank d_out, fit on that seed's training
    split to match run_experiment's default L_init) are evaluated on that seed's final
    evaluation pool (test set if given, else its validation split). precision_at_k is
    resolved once (k = 0 -> R) so all seeds and baselines share the same k values.

    By default (split_seed unset), each seed uses its own train/val split, mixing split
    and training variability. Passing a fixed split_seed isolates training variability;
    split_seed_mode records which was used.

    The reported 95% t-interval over seed-level paired deltas reflects only seed-to-seed
    variability on the evaluation pool, not document-sampling or test-set uncertainty
    (see eval_learned_metric.py for paired bootstraps). Warns when n_seeds < 2 (SD and
    interval are NaN) or n_seeds < 5 (df <= 3). Returns a dict with keys precision_at_k,
    final_eval_splits, baseline, after, delta_stats, interval_type, interval_excludes,
    and split_seed_mode."""
    _INTERVAL_TYPE = "95% t-interval over seed-level paired deltas"
    _INTERVAL_EXCLUDES = "document-sampling and test-set uncertainty"
    validate_hyperparams(context=name, n_seeds=n_seeds, **kwargs)
    d_out_cfg    = kwargs.get("d_out", 0)
    n_classes    = kwargs.get("n_classes", 2)
    eval_frac    = kwargs.get("eval_frac", 0.1)
    split_seed_cfg = kwargs.get("split_seed")

    if d_out_cfg == 0 or d_out_cfg >= d_in:
        d_out = d_in
    else:
        d_out = d_out_cfg

    labels_np = np.asarray(labels)

    # resolve k=0 against the shared final-eval pool so every seed/baseline uses the
    # same k. without test_labels, peek at seed 0's val split for sizing only:
    # per-class sizes don't depend on the seed (same eval_frac), so neither does R,
    # and no seed-0 membership leaks anywhere
    if test_labels is not None:
        _final_labels_for_k = np.asarray(test_labels)
    else:
        _peek_split_seed = split_seed_cfg if split_seed_cfg is not None else 0
        _, _peek_val_idx = stratified_split(labels_np, n_classes, eval_frac, _peek_split_seed)
        _final_labels_for_k = labels_np[_peek_val_idx]
    precision_at_k = resolve_precision_ks(
        kwargs.get("precision_at_k", 10), _final_labels_for_k, n_classes, same_set=True)
    kwargs["precision_at_k"] = precision_at_k

    def _fmt(md):
        return "precision[" + ", ".join(f"@{kv}={md[kv]:.3%}" for kv in precision_at_k) + "]"

    def _prec(projection, emb, lab):
        # same-pool (query = DB = emb, self excluded via object identity), to match
        # resolve_precision_ks(same_set=True) and run_experiment's [After]
        curve = retrieval_per_query(emb, lab, emb, lab, projection,
                                    max(precision_at_k), "precision")
        return {kv: float(curve[:, kv - 1].mean()) for kv in precision_at_k}

    embedding_diagnostics(name, pooled, labels, n_classes)

    per_seed = {kv: {"learned": [], "full": [], "pca": []} for kv in precision_at_k}
    final_splits = []

    for seed in range(n_seeds):
        split_seed = split_seed_cfg if split_seed_cfg is not None else seed
        train_idx, val_idx = stratified_split(labels_np, n_classes, eval_frac, split_seed)
        train_pool_emb = pooled[train_idx]

        if test_pooled is not None and test_labels is not None:
            final_emb, final_lab, final_split = test_pooled, test_labels, "test"
        else:
            final_emb, final_lab, final_split = pooled[val_idx], labels[val_idx], "validation"
        final_splits.append(final_split)

        # PCA on THIS seed's train split, same call run_experiment makes with
        # L_init=None, so baseline and anchor are the same matrix
        L_full = jnp.eye(d_in, dtype=jnp.float32)
        L_pca_seed = pca_projection(train_pool_emb, d_out) if d_out < d_in else L_full

        base_full = _prec(L_full, final_emb, final_lab)
        base_pca = _prec(L_pca_seed, final_emb, final_lab) if d_out < d_in else base_full

        save_L_path = (
            os.path.join(save_L_dir, f"{name}_seed{seed}.npy")
            if save_L_dir is not None else None
        )
        run_kwargs = dict(kwargs)  # L_init=None: run_experiment fits its own PCA on its own train split
        (after, run_data) = run_experiment(
            f"{name} (seed={seed})", pooled, labels, d_in,
            seed=seed, save_L_path=save_L_path,
            test_pooled=test_pooled, test_labels=test_labels,
            save_run_data=save_run_data, **run_kwargs
        )
        if save_run_data and run_data and save_run_data_dir is not None:
            rd_path = os.path.join(save_run_data_dir, f"{name}_seed{seed}.npz")
            np.savez(rd_path, **run_data)
            print(f"  Saved run data to {rd_path}")

        for kv in precision_at_k:
            per_seed[kv]["learned"].append(after[kv])
            per_seed[kv]["full"].append(base_full[kv])
            per_seed[kv]["pca"].append(base_pca[kv])

        print(f"  [seed={seed}, final_eval={final_split}] "
              f"full: {_fmt(base_full)}  PCA rank {d_out}: {_fmt(base_pca)}")

    def _paired_ci(delta, ci=0.95):
        """Return (mean, sd, lo, hi) for a two-sided t-interval at level ci over delta
        (ddof=1). Returns NaN for sd, lo, and hi when len(delta) < 2."""
        d = np.asarray(delta, dtype=np.float64)
        n = len(d)
        mean = float(d.mean())
        if n < 2:
            return mean, float("nan"), float("nan"), float("nan")
        sd = float(d.std(ddof=1))
        se = sd / np.sqrt(n)
        from scipy import stats as _stats
        tcrit = float(_stats.t.ppf(0.5 + ci / 2, df=n - 1))
        return mean, sd, mean - tcrit * se, mean + tcrit * se

    after_agg = {kv: np.array(per_seed[kv]["learned"]) for kv in precision_at_k}
    baseline_agg = {
        kv: {
            "full": np.array(per_seed[kv]["full"]),
            "pca":  np.array(per_seed[kv]["pca"]),
        }
        for kv in precision_at_k
    }

    split_seed_mode = f"fixed:{split_seed_cfg}" if split_seed_cfg is not None else "per_seed"
    print(f"\n  {name} over {n_seeds} seeds "
          f"(final_eval splits: {sorted(set(final_splits))}; split_seed={split_seed_mode}; "
          f"{_INTERVAL_TYPE} -- EXCLUDES {_INTERVAL_EXCLUDES}):")
    if n_seeds < 2:
        print(f"  [Warning] n_seeds={n_seeds}: SD and the interval below are NOT ESTIMABLE "
              f"(reported as NaN) -- do not report them as evidence of anything.")
    elif n_seeds < 5:
        print(f"  [Warning] n_seeds={n_seeds}: df={n_seeds - 1} <= 3, so the interval below is "
              f"too wide and unstable to support an inferential claim; treat it as descriptive "
              f"only. Production default is 5 seeds (see metric_learning_run.py --n_seeds).")
    delta_stats = {}
    for kv in precision_at_k:
        label = f"precision@{kv}"
        arr = after_agg[kv]
        full_arr, pca_arr = baseline_agg[kv]["full"], baseline_agg[kv]["pca"]
        m_full, sd_full, lo_full, hi_full = _paired_ci(arr - full_arr)
        m_pca, sd_pca, lo_pca, hi_pca = _paired_ci(arr - pca_arr)
        delta_stats[kv] = {"full": (m_full, sd_full, lo_full, hi_full),
                           "pca":  (m_pca, sd_pca, lo_pca, hi_pca)}
        arr_sd = arr.std(ddof=1) if n_seeds > 1 else float("nan")
        full_sd = full_arr.std(ddof=1) if n_seeds > 1 else float("nan")
        pca_sd = pca_arr.std(ddof=1) if n_seeds > 1 else float("nan")
        print(f"    [{label}]")
        print(f"      learned:    {arr.mean():.1%} ± {arr_sd:.1%} (SD over seeds)")
        print(f"      full:       {full_arr.mean():.1%} ± {full_sd:.1%}")
        print(f"      PCA:        {pca_arr.mean():.1%} ± {pca_sd:.1%}")
        print(f"      delta_full: {m_full:+.1%}  (95% t-interval over seed-level paired deltas "
              f"[{lo_full:+.1%}, {hi_full:+.1%}])")
        print(f"      delta_pca:  {m_pca:+.1%}  (95% t-interval over seed-level paired deltas "
              f"[{lo_pca:+.1%}, {hi_pca:+.1%}])")

    return {
        "precision_at_k": precision_at_k,
        "final_eval_splits": final_splits,
        "baseline": baseline_agg,
        "after": after_agg,
        "delta_stats": delta_stats,
        "interval_type": _INTERVAL_TYPE,
        "interval_excludes": _INTERVAL_EXCLUDES,
        "split_seed_mode": split_seed_mode,
    }

def get_max_memory_mb():
    """Peak resident set size (RSS) of this process in MiB (assumes Linux ru_maxrss in
    KiB; macOS reports bytes)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / 1024


def format_duration(seconds):
    """Format a duration in seconds as H:MM:SS.ss (or M:SS.ss under one hour)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:05.2f}"
    return f"{m}:{s:05.2f}"
