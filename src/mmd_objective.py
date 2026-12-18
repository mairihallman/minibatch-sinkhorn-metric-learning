"""Gaussian-kernel version of the contrastive loss in metric_learning.py.

Replaces every Sinkhorn divergence with the biased (V-statistic) empirical MMD^2 of the
projected batches:

    S_mmd(LA, LB) = mean k(LA, LA) + mean k(LB, LB) - 2 mean k(LA, LB)
    k(u, v) = exp(-||u - v||^2 / (2 sigma^2))

Keeping the diagonal makes this non-negative, unlike the unbiased U-statistic (Gretton
et al. 2012). For each divergence, sigma is the median Euclidean distance over all pairs
of points in the combined projected batches (excluding self-pairs). Squared distances
are floored at metric_learning._EPSILON_FLOOR (1e-12) before taking the median. All
three kernel matrices share sigma, and gradients flow through it as in
metric_learning._resolve_eps. Where that floor is inactive, S_mmd(cLA, cLB) = S_mmd(LA,
LB) for c > 0. The log ratio is therefore scale-invariant, and regularization identifies
the scale of L when reg_lambda > 0. The rest of training and evaluation uses
metric_learning.py unchanged.

Return tuples match the originals, with 0.0 for iteration counts, 1.0 for convergence
fractions, and True for all_converged. Only the Sinkhorn convergence checks in
run_experiment are bypassed; checks for non-positive or non-finite divergences and
non-finite losses, gradients, or updates still run. epsilon, max_iter, and threshold are
accepted and ignored.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def patch(module):
    """Replace train_grads and validation_loss_contrastive on module (metric_learning)
    with the Gaussian-kernel versions. Call before ot_diagnostics.install, if used."""
    floor = module._DIVERGENCE_FLOOR
    sq_floor = module._EPSILON_FLOOR      # keeps sigma > 0 on a collapsed geometry
    default_threshold = module._SINKHORN_THRESHOLD

    def s_mmd(x, y):
        n = x.shape[0]
        z = jnp.concatenate([x, y], axis=0)
        z = z - z.mean(axis=0)            # distances don't care, but smaller norms = less cancellation below
        sq = jnp.sum(z ** 2, axis=1)
        gram = jnp.dot(z, z.T, precision=jax.lax.Precision.HIGHEST)   # not tf32, within mmd is tiny
        d2 = jnp.maximum(sq[:, None] + sq[None, :] - 2.0 * gram, 0.0)

        iu, ju = np.triu_indices(z.shape[0], k=1)
        sigma = jnp.median(jnp.sqrt(jnp.maximum(d2[iu, ju], sq_floor)))
        k = jnp.exp(-d2 / (2.0 * jnp.maximum(sigma ** 2, sq_floor)))

        # diagonal stays in (V-statistic), that's what makes it nonnegative
        return jnp.mean(k[:n, :n]) + jnp.mean(k[n:, n:]) - 2.0 * jnp.mean(k[:n, n:])

    s_mmd_batch = jax.vmap(s_mmd)

    @partial(jax.jit, static_argnames=["max_iter"])
    def train_grads_mmd(L, L_init,
                        x_a, x_a_prime, x_b, x_b_prime,
                        reg_lambda, epsilon=0.05, max_iter=300,
                        threshold=default_threshold, within_floor=1e-6):
        def loss_fn(L):
            za, za_prime = x_a @ L.T, x_a_prime @ L.T
            zb, zb_prime = x_b @ L.T, x_b_prime @ L.T

            between = 0.5 * (s_mmd(za, zb) + s_mmd(za_prime, zb_prime))
            within  = 0.5 * (s_mmd(za, za_prime) + s_mmd(zb, zb_prime))
            reg = reg_lambda * jnp.sum((L - L_init) ** 2)

            between_safe = jnp.maximum(between, floor)
            within_safe = jnp.maximum(within, jnp.maximum(within_floor, floor))
            loss = -jnp.log(between_safe) + jnp.log(within_safe) + reg

            one, zero = jnp.float32(1.0), jnp.float32(0.0)
            return loss, (between, within, reg, one, one, one, one, zero, one)

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(L)
        return (loss, grads) + aux

    @partial(jax.jit, static_argnames=["max_iter"])
    def validation_loss_contrastive_mmd(L, L_init, class_batches, reg_lambda, epsilon=0.05,
                                        max_iter=300, threshold=default_threshold,
                                        within_floor=1e-6):
        K = class_batches.shape[1]
        projected = class_batches @ L.T                    # (R, K, 2, batch, d_out)
        reg = reg_lambda * jnp.sum((L - L_init) ** 2)

        pair_i = jnp.array([i for i in range(K) for j in range(i + 1, K)])
        pair_j = jnp.array([j for i in range(K) for j in range(i + 1, K)])

        def one_repeat(proj_r):
            xa, xap = proj_r[pair_i, 0], proj_r[pair_i, 1]
            xb, xbp = proj_r[pair_j, 0], proj_r[pair_j, 1]
            b1 = s_mmd_batch(xa, xb)
            b2 = s_mmd_batch(xap, xbp)
            wc = s_mmd_batch(proj_r[:, 0], proj_r[:, 1])   # each W_c once, reused for K-1 pairs

            between_pair = 0.5 * (b1 + b2)                 # (P,)
            within_pair = 0.5 * (wc[pair_i] + wc[pair_j])  # (P,)
            ell = (-jnp.log(jnp.maximum(between_pair, floor))
                   + jnp.log(jnp.maximum(within_pair, jnp.maximum(within_floor, floor))))

            all_div = jnp.concatenate([between_pair, within_pair, wc])
            div_valid = jnp.all(jnp.isfinite(all_div)) & jnp.all(all_div > 0.0)
            return jnp.mean(ell), jnp.mean(between_pair), jnp.mean(within_pair), div_valid

        losses, betweens, withins, div_valid_all = jax.vmap(one_repeat)(projected)

        loss = jnp.mean(losses) + reg
        all_valid = jnp.logical_and(jnp.all(div_valid_all),
                                    jnp.logical_and(jnp.isfinite(loss), jnp.isfinite(reg)))
        return (loss, jnp.mean(betweens), jnp.mean(withins), reg,
                jnp.float32(0.0), jnp.float32(1.0), jnp.array(True), all_valid)

    module.train_grads = train_grads_mmd
    module.validation_loss_contrastive = validation_loss_contrastive_mmd
