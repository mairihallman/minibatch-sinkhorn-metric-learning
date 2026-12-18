"""Linear-kernel version of the contrastive loss in metric_learning.py.

Replaces every Sinkhorn divergence with ||mean(LA) - mean(LB)||^2. This is the limit of
the debiased Sinkhorn divergence as epsilon -> infinity. The rest of training and
evaluation uses metric_learning.py unchanged.

Return tuples match the originals, with 0.0 for iteration counts, 1.0 for convergence
fractions, and True for all_converged. Only the Sinkhorn convergence checks in
run_experiment are bypassed; checks for non-positive or non-finite divergences and
non-finite losses, gradients, or updates still run. epsilon, max_iter, and threshold are
accepted and ignored.
"""

from functools import partial

import jax
import jax.numpy as jnp


def patch(module):
    """Replace train_grads and validation_loss_contrastive on module (metric_learning)
    with the linear-kernel versions. Call before ot_diagnostics.install, if used."""
    floor = module._DIVERGENCE_FLOOR
    default_threshold = module._SINKHORN_THRESHOLD

    def s_mean(x, y):
        return jnp.sum((x.mean(axis=0) - y.mean(axis=0)) ** 2)

    @partial(jax.jit, static_argnames=["max_iter"])
    def train_grads_mean(L, L_init,
                         x_a, x_a_prime, x_b, x_b_prime,
                         reg_lambda, epsilon=0.05, max_iter=300,
                         threshold=default_threshold, within_floor=1e-6):
        def loss_fn(L):
            za, za_prime = x_a @ L.T, x_a_prime @ L.T
            zb, zb_prime = x_b @ L.T, x_b_prime @ L.T

            between = 0.5 * (s_mean(za, zb) + s_mean(za_prime, zb_prime))
            within  = 0.5 * (s_mean(za, za_prime) + s_mean(zb, zb_prime))
            reg = reg_lambda * jnp.sum((L - L_init) ** 2)

            between_safe = jnp.maximum(between, floor)
            within_safe = jnp.maximum(within, jnp.maximum(within_floor, floor))
            loss = -jnp.log(between_safe) + jnp.log(within_safe) + reg

            one, zero = jnp.float32(1.0), jnp.float32(0.0)
            return loss, (between, within, reg, one, one, one, one, zero, one)

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(L)
        return (loss, grads) + aux

    @partial(jax.jit, static_argnames=["max_iter"])
    def validation_loss_contrastive_mean(L, L_init, class_batches, reg_lambda, epsilon=0.05,
                                         max_iter=300, threshold=default_threshold,
                                         within_floor=1e-6):
        K = class_batches.shape[1]
        projected = class_batches @ L.T                    # (R, K, 2, batch, d_out)
        reg = reg_lambda * jnp.sum((L - L_init) ** 2)

        pair_i = jnp.array([i for i in range(K) for j in range(i + 1, K)])
        pair_j = jnp.array([j for i in range(K) for j in range(i + 1, K)])

        means = projected.mean(axis=3)                     # (R, K, 2, d_out)
        b1 = jnp.sum((means[:, pair_i, 0] - means[:, pair_j, 0]) ** 2, axis=-1)   # (R, P)
        b2 = jnp.sum((means[:, pair_i, 1] - means[:, pair_j, 1]) ** 2, axis=-1)
        wc = jnp.sum((means[:, :, 0] - means[:, :, 1]) ** 2, axis=-1)             # (R, K)

        between_pair = 0.5 * (b1 + b2)
        within_pair = 0.5 * (wc[:, pair_i] + wc[:, pair_j])
        ell = (-jnp.log(jnp.maximum(between_pair, floor))
               + jnp.log(jnp.maximum(within_pair, jnp.maximum(within_floor, floor))))

        all_div = jnp.concatenate([between_pair, within_pair, wc], axis=1)        # (R, P+P+K)
        div_valid_all = jnp.all(jnp.isfinite(all_div) & (all_div > 0.0), axis=1)

        loss = jnp.mean(jnp.mean(ell, axis=1)) + reg
        all_valid = jnp.logical_and(jnp.all(div_valid_all),
                                    jnp.logical_and(jnp.isfinite(loss), jnp.isfinite(reg)))
        return (loss, jnp.mean(between_pair), jnp.mean(within_pair), reg,
                jnp.float32(0.0), jnp.float32(1.0), jnp.array(True), all_valid)

    module.train_grads = train_grads_mean
    module.validation_loss_contrastive = validation_loss_contrastive_mean
